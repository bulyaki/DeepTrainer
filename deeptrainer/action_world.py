"""Reproducible action-conditioned latent rollouts. Simulation only."""
import hashlib
import math

from .common import digest, guard


def _number(x, limit):
    return type(x) in (int, float) and -limit <= x <= limit


def _vector(row, size, limit=1):
    if not isinstance(row, list) or len(row) != size or not all(_number(x, limit) for x in row):
        raise ValueError(f"Expected {size} finite numbers between {-limit} and {limit}")
    return [float(x) for x in row]


def _settings(p):
    allowed = {"model", "observation", "goal_image", "start", "goal", "state", "actions",
               "horizon", "samples", "seed", "scale", "revision"}
    if set(p) - allowed:
        raise ValueError("Unknown action parameters. Future observations cannot be supplied.")
    files = [p.get(k, "") for k in ("model", "observation", "goal_image")]
    if not all(isinstance(x, str) for x in files) or (any(files) and not all(files)):
        raise ValueError("Choose a prepared V-JEPA 2-AC folder, one observation and one goal image together")
    ac = bool(files[0])
    h, samples = p.get("horizon", 1 if ac else 4), p.get("samples", 0 if ac else 4)
    seed, scale = p.get("seed", 17), p.get("scale", 1.)
    if (type(h) is not int or not 1 <= h <= (4 if ac else 32)
            or type(samples) is not int or not 0 <= samples <= (8 if ac else 32)
            or type(seed) is not int or not 0 <= seed < 2**31
            or not _number(scale, 4) or scale <= 0):
        raise ValueError("Check horizon, sample count, seed and action scale (0, 4]")
    sequences = p.get("actions", [])
    if (not isinstance(sequences, list) or len(sequences) > (8 if ac else 24) or
            any(not isinstance(seq, list) or len(seq) != h for seq in sequences)):
        raise ValueError("Supply bounded action sequences with one vector per horizon step")
    start = _vector(p.get("start", [.2, .25]), 2)
    goal = _vector(p.get("goal", [.8, .7]), 2)
    pose = _vector(p.get("state", [0]*7), 7, 10)
    if min(start+goal) < 0 or not 0 <= pose[-1] <= 1:
        raise ValueError("Image coordinates and gripper closedness must be in [0, 1]")
    d = 7 if ac else 2
    candidates = [("No action", [[0.]*d for _ in range(h)])]
    for i, seq in enumerate(sequences):
        candidates.append((f"Input {i+1}", [_vector(row, d, math.pi if ac else 1) for row in seq]))
    if not sequences:
        if ac:
            candidates.append(("Move +X", [[.04, 0., 0., 0., 0., 0., 0.]]*h))
        else:
            delta = [(b-a)/h for a, b in zip(start, goal)]
            candidates.extend([("Direct", [delta]*h), ("Horizontal", [[delta[0], 0.]]*h),
                               ("Vertical", [[0., delta[1]]]*h)])
    if ac and (len(candidates)+samples)*h > 24:
        raise ValueError("At most 24 total V-JEPA 2-AC rollout steps per run")
    return files, h, seed, samples, scale, candidates, start, goal, pose


def _pose_step(state, action):
    """Apply xyz Euler increments as R_delta @ R_current, in the DROID convention."""
    import torch
    def matrix(rotation):
        a, b, c = rotation
        x, y, z = map(math.sin, (a, b, c))
        u, v, w = map(math.cos, (a, b, c))
        return torch.tensor([[w*v, w*y*x-z*u, w*y*u+z*x],
                             [z*v, z*y*x+w*u, z*y*u-w*x], [-y, v*x, v*u]], dtype=torch.float64)
    out = state + action
    r = matrix(action[3:6].tolist()) @ matrix(state[3:6].tolist())
    pitch = math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0]))
    if abs(math.cos(pitch)) < 1e-7:
        roll, yaw = math.atan2(-r[1, 2], r[1, 1]), 0.
    else:
        roll, yaw = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    out[3:6] = out.new_tensor([roll, pitch, yaw])
    out[-1].clamp_(0., 1.)
    return out


def _centroid(points):
    """Render subpixel dots on a 32 × 32 image and encode their first moments."""
    import torch
    axis = torch.arange(32, dtype=points.dtype)
    weights = (1-(31*points[..., None]-axis).abs()).clamp_min(0)
    images = weights[:, 1, :, None]*weights[:, 0, None, :]
    return torch.stack((images.sum(1) @ axis, images.sum(2) @ axis), 1)/31.


def _demo(start, goal):
    """Fit the transition on independent pairs with known actions, then freeze it."""
    import torch
    rng = torch.Generator().manual_seed(27183)
    samples = torch.rand(288, 4, generator=rng, dtype=torch.float64)
    original, moved = samples[:, :2], samples[:, 2:]
    features = torch.cat((_centroid(original), moved-original), dim=1)
    targets = _centroid(moved)
    train = features[:256]
    coefficients = torch.linalg.solve(train.T @ train, train.T @ targets[:256])
    error = (features[256:] @ coefficients-targets[256:]).abs().mean().item()
    observation, desired = _centroid(torch.tensor([start, goal], dtype=torch.float64))
    metadata = dict(encoder="32 × 32 intensity centroid", predictor="Linear latent dynamics · least squares",
                    revision=digest(["dot-1", 27183, coefficients.tolist()]), parameters=8,
                    training="256 synthetic dot transitions · 32 held out · seed 27183",
                    validation_mae=error, axes=["Δx", "Δy"], units="Fraction of image · right and down",
                    source="Generated offline", weights=coefficients.tolist())
    return observation, desired, coefficients, metadata


def _summary(z, goal, initial):
    import torch
    import torch.nn.functional as F
    distances = (z-goal).abs()
    return dict(cost=distances.mean().item(), drift=(z-initial).abs().mean().item(),
                cosine=F.cosine_similarity(z.flatten(), goal.flatten(), dim=0).item(),
                residual=distances.mean(-1).tolist() if z.ndim == 2 else distances.tolist(),
                latent_sha256=hashlib.sha256(z.contiguous().numpy().tobytes()).hexdigest())


def _rollout(initial, state, actions, model, coefficients, ctx, on_step):
    """Blind rollout. The scoring target is deliberately absent from this interface."""
    import torch
    history, poses = [initial], [state]
    for i, action in enumerate(actions):
        ctx.check()
        if model is None:
            z = (torch.cat((history[-1], action)) @ coefficients).clamp(0., 1.)
            pose = z
        else:
            z = model.next_state(history, actions[:i+1], torch.stack(poses))
            pose = _pose_step(poses[-1], action)
        poses.append(pose)
        history.append(z)
        on_step(i+1)
    return history, poses


def run(params, ctx):
    import torch
    files, h, seed, count, scale, candidates, start, goal, pose = _settings(params)
    ctx.check()
    guard(2 << 20, ctx.memory)
    ac = bool(files[0])
    rng = torch.Generator().manual_seed(seed)
    for i in range(count):
        noise = torch.rand(h, 3 if ac else 2, generator=rng)*2-1
        sequence = torch.cat((.06*noise, torch.zeros(h, 4)), dim=1) if ac else noise*.25
        candidates.append((f"Sample {i+1}", sequence.tolist()))
    with torch.inference_mode():
        model = coefficients = None
        previews = []
        if ac:
            from .ac_weights import Checkpoint, META_REVISION
            from .jepa import _frames
            frames, previews = _frames(files[1:], 2, 256, ctx)
            pixels = ((frames.float()/255-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225]))
            model = Checkpoint(files[0], ctx, h)
            if params.get("revision") and params["revision"] != model.revision:
                raise ValueError("Changed V-JEPA 2-AC checkpoint")
            initial, desired = model.encode(pixels.permute(0, 3, 1, 2))
            state = torch.tensor(pose, dtype=torch.float32)
            metadata = dict(encoder="ViT-g/16 · 40 layers", predictor="V-JEPA 2-AC · 24 causal layers",
                            revision=model.revision, parameters=model.parameters, source=model.source,
                            training="Meta V-JEPA 2-AC · DROID" if model.revision == META_REVISION else "Local AC weights · provenance unknown",
                            axes=["Δx", "Δy", "Δz", "Δroll", "Δpitch", "Δyaw", "Δgrip"],
                            units="Metres · XYZ Euler radians · gripper closedness in [0, 1]",
                            images=[hashlib.sha256(image.numpy().tobytes()).hexdigest() for image in frames])
        else:
            if params.get("revision"):
                raise ValueError("A checkpoint revision requires the associated model folder")
            initial, desired, coefficients, metadata = _demo(start, goal)
            state = initial
            ctx.progress(.4, "Fitted and validated on independent dot transitions")
        results = []
        for index, (name, sequence) in enumerate(candidates):
            def progress(step):
                frac = (index*h + step)/(len(candidates)*h)
                ctx.progress(.4 + .59*frac, f"{name} · predicted {step}/{h}")
            actions = torch.tensor(sequence, dtype=initial.dtype)*scale
            history, poses = _rollout(initial, state, actions, model, coefficients, ctx, progress)
            steps = [dict(_summary(z, desired, initial), pose=p.tolist()) for z, p in zip(history, poses)]
            results.append(dict(name=name, actions=actions.tolist(), steps=steps, terminal=steps[-1]["cost"],
                                mean_cost=sum(s["cost"] for s in steps[1:])/h))
        if model:
            model.verify()
        lowest = min(row["terminal"] for row in results)
        winner = next(i for i, row in enumerate(results)
                      if row["terminal"]-lowest <= 32*torch.finfo(initial.dtype).eps)
        ctx.progress(1., "Compared terminal latent errors with the no-action control")
        return dict(schema="DEEPTRAINER.action-world/1", mode="vjepa2-ac" if ac else "dot",
                    model=metadata, seed=seed, horizon=h, scale=scale, samples=count,
                    start=state.tolist(), goal=None if ac else desired.tolist(), previews=previews,
                    input_id=digest(params), candidates=results, winner=winner,
                    actions=results[winner]["actions"], cost=results[winner]["terminal"],
                    improvement=results[0]["terminal"]-results[winner]["terminal"],
                    objective="Minimum terminal mean absolute latent error. Ties within 32 machine epsilons favor the earlier sequence.",
                    notes=["Offline simulation only. No hardware commands.",
                           "Each candidate starts at the same observation. The goal is used to score latent predictions.",
                           "Pose is a kinematic estimate. The model predicts visual features." if ac else
                           "Synthetic demonstration. Predicted dot positions are clipped to the image."])


OPERATIONS = {"action_world": run}
EXAMPLES = {"action_world": dict(model="", observation="", goal_image="", start=[.2,.25], goal=[.8,.7],
                                  state=[0.]*7, actions=[], horizon=4, samples=4, seed=17, scale=1.)}
