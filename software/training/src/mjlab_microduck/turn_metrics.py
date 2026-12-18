"""Fixed joystick protocol and physical metrics for the HD1910 turn policy."""

import numpy as np


RATES = (-1.5, -0.75, -0.3, 0.0, 0.3, 0.75, 1.5)
HZ = 50
START, RELEASE, END = HZ, 5 * HZ, 7 * HZ
SEQUENCE = ((1, 0.), (2, .6), (2, 0.), (2, -1.2), (2, 0.),
            (2, .9), (2, -.45), (2, 0.))


def _measure(qpos, done):
    valid = ~done.any(axis=0) & np.isfinite(qpos).all(axis=(0, 2))
    xy = qpos[:, :, :2].astype(np.float64)
    w, x, y, z = qpos[:, :, 3:7].astype(np.float64).transpose(2, 0, 1)
    yaw = np.unwrap(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)), axis=0)
    tilt = np.degrees(np.arccos(np.clip(1 - 2*(x*x + y*y), -1, 1)))
    return valid, xy, yaw, tilt


def summarize(qpos, done, rates):
    """Consume [time, world, qpos] including t=0. Count any reset as failure."""
    assert len(qpos) == END + 1 and done.shape == (END, len(rates))
    valid, xy, yaw, tilt = _measure(qpos, done)
    run_rate = (yaw[RELEASE] - yaw[START]) / ((RELEASE - START) / HZ)
    xy_peak = np.linalg.norm(xy[START:] - xy[START], axis=2).max(axis=0)
    stop_peak = np.degrees(np.abs(yaw[RELEASE:] - yaw[RELEASE]).max(axis=0))
    idle_yaw = np.degrees(np.ptp(yaw[END-HZ:], axis=0))
    idle_xy = np.linalg.norm(xy[END-HZ:] - xy[END-HZ], axis=2).max(axis=0)
    metrics = dict(rate_rad_s=run_rate, error_rad_s=abs(run_rate-rates),
                   drift_cm=100*xy_peak, release_deg=stop_peak,
                   idle_yaw_span_deg=idle_yaw, idle_drift_cm=100*idle_xy,
                   peak_tilt_deg=tilt.max(axis=0))
    # Explicit, provisional simulation criteria. Always report raw measurements.
    passed = (valid & (abs(run_rate-rates) <= np.maximum(.10, .2*abs(rates)))
              & (xy_peak <= .10) & (stop_peak <= 15)
              & (idle_yaw <= 5) & (idle_xy <= .02))
    groups = []
    for rate in np.unique(rates):
        mask = rates == rate
        ok = mask & valid
        row = dict(command=float(rate), total=int(mask.sum()), completed=int(ok.sum()),
                   passed=int(passed[mask].sum()))
        for name, values in metrics.items():
            row[name] = (dict(median=float(np.median(values[ok])),
                              p90=float(np.percentile(values[ok], 90))) if ok.any() else None)
        groups.append(row)
    return dict(total=len(rates), completed=int(valid.sum()), passed=int(passed.sum()),
                by_command=groups)


def summarize_footwork(qpos, done, rates, *, sole_z, contact, force_n,
                       speed_xy, spin_z, left_hip_yaw):
    """Median trial measurements. Trace row t is the result of physics step t.

    A completed step needs continuous single support >=60 ms and >=4 mm
    whole-sole clearance, followed by touchdown. Count even low swings in
    the peak statistics. Limit per-step yaw to pairs of alternating landings.
    """
    valid, _, yaw, _ = _measure(qpos, done)
    contact = contact.astype(bool)
    loaded = contact & (force_n >= .5)
    swing = ~contact & loaded[..., ::-1]
    rows = []
    for command in np.unique(rates):
        trials = np.flatnonzero(valid & (rates == command))
        metrics = {}

        def record(name, number):
            if number is not None:
                metrics.setdefault(name, []).append(number)

        for i in trials:
            window = (slice(START, RELEASE), i)
            z = sole_z[window] * 1000
            support = loaded[window]
            both = support.all(axis=1)
            record("max_clearance_mm", z.max())
            record("supported_lift_10mm_fraction", (swing[window] & (z >= 10)).any(1).mean())
            record("double_support_spin_s",
                   (both & (spin_z[window].max(axis=1) > .5)).sum() / HZ)
            record("loaded_foot_path_cm", (speed_xy[window] * support).sum() * 100 / HZ)
            record("double_support_after_release_fraction",
                   loaded[RELEASE + 13:RELEASE + HZ, i].all(axis=1).mean())
            hip = left_hip_yaw[window]
            freqs = np.fft.rfftfreq(len(hip), 1 / HZ)
            spectrum = abs(np.fft.rfft((hip - hip.mean()) * np.hanning(len(hip))))
            band = (freqs >= 1) & (freqs <= 12)
            if np.ptp(hip) > 1e-4:
                record("left_hip_peak_hz", freqs[band][spectrum[band].argmax()])
            events = []
            peaks = []
            for side in range(2):
                edges = np.diff(swing[window][:, side].astype(int), prepend=0, append=0)
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                    if b >= len(z) or not contact[START + b, i, side]:
                        continue
                    peak = z[a:b, side].max()
                    peaks.append(peak)
                    if b - a >= 3 and peak >= 4:
                        events.append((b, side, b - a))
            events.sort()
            record("step_count", len(events))
            record("swing_count", len(peaks))
            if peaks:
                record("swing_peak_mm", np.median(peaks))
            if events:
                record("step_duration_ms", np.median([e[2] for e in events]) * 1000 / HZ)
            if len(events) >= 2:
                pairs = [(a[0], b[0]) for a, b in zip(events, events[1:]) if a[1] != b[1]]
                record("alternating_fraction", len(pairs) / (len(events) - 1))
                if pairs and command:
                    angles = [yaw[START+b+1, i] - yaw[START+a+1, i] for a, b in pairs]
                    record("yaw_per_step_deg", np.sign(command) * np.degrees(np.median(angles)))
        rows.append(dict(command=float(command), completed=len(trials),
                         medians={k: float(np.median(v)) for k, v in metrics.items()},
                         samples={k: len(v) for k, v in metrics.items()}))
    return rows


def summarize_sequence(qpos, done, signs):
    """Require every segment to meet the same criteria, including the reversal."""
    valid, xy, yaw, _ = _measure(qpos, done)
    peak = np.linalg.norm(xy[START:] - xy[START], axis=2).max(axis=0)
    passed = valid & (peak <= .10)
    rows = []
    start = 0
    for seconds, rate in SEQUENCE:
        end = start + seconds * HZ
        actual = (yaw[end] - yaw[start]) / seconds
        row = dict(start_s=start / HZ, duration_s=seconds, command=rate)
        if rate:
            ok = abs(actual - rate * signs) <= max(.10, .20 * abs(rate))
            row["median_rate_rad_s"] = (float(np.median((actual * signs)[valid]))
                                        if valid.any() else None)
        elif start:
            extra = np.degrees(abs(yaw[start:end+1] - yaw[start]).max(axis=0))
            span = np.degrees(np.ptp(yaw[end-HZ:end+1], axis=0))
            drift = np.linalg.norm(xy[end-HZ:end+1] - xy[end-HZ], axis=2).max(axis=0)
            ok = (extra <= 15) & (span <= 5) & (drift <= .02)
            row["p90_release_deg"] = (float(np.percentile(extra[valid], 90))
                                      if valid.any() else None)
        else:
            start = end
            continue
        row["passed"] = int((valid & ok).sum())
        passed &= ok
        rows.append(row)
        start = end
    assert len(qpos) == start + 1
    return dict(total=len(signs), completed=int(valid.sum()), passed=int(passed.sum()),
                p90_drift_cm=float(np.percentile(100 * peak[valid], 90)) if valid.any() else None,
                segments=rows)
