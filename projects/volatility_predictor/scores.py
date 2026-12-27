import numpy as np

def log_error(predicted, actual):
    assert (predicted > 0).all()
    assert (actual > 0).all()
    miss = np.log(predicted) - np.log(actual)
    root_mean_squared_error = np.sqrt(np.mean(miss **2))
    return root_mean_squared_error

def coverage(lower, upper, actual):
    inside = (actual >= lower) & (actual <= upper)
    return inside.mean()

def log_width(lower, upper):
    assert (lower > 0).all()
    widths = np.log(upper) - np.log(lower)
    return widths.mean()

def pinball_loss(predicted, actual, share):
    miss = actual - predicted
    charge = np.maximum(share * miss, (share - 1) * miss)
    return charge.mean()

def band_report(edges, actual):
    bands = {"50%": (2, 4), "80%": (1, 5), "95%": (0, 6)}
    report = {}
    for name, (low, high) in bands.items():
        lower = edges[:, low]
        upper = edges[:, high]
        report[f"coverage {name}"] = coverage(lower, upper, actual)
        report[f"width {name}"] = (upper - lower).mean()
    return report

def edges_loss(edges, actual, shares):
    losses = [pinball_loss(edges[:, column], actual, share) for column, share in enumerate(shares)]
    return float(np.mean(losses))

def stretches(today, cuts):
    calm = today < cuts[0]
    stormy = today > cuts[1]
    return {"calm": calm, "middle": ~calm & ~stormy, "stormy": stormy}

def full_report(edges, actual, today, cuts, shares):
    rows = {"all": np.ones(len(actual), dtype=bool), **stretches(today, cuts)}
    report = {}
    for name, chosen in rows.items():
        part = band_report(edges[chosen], actual[chosen])
        part["pinball loss"] = edges_loss(edges[chosen], actual[chosen], shares)
        part["days"] = int(chosen.sum())
        report[name] = {key: float(value) if key != "days" else value for key, value in part.items()}
    return report
