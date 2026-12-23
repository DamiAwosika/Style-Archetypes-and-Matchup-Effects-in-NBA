"""
How big does a style effect have to be before I could actually detect it?

    python power_check.py

The question behind this: should the project be evaluated on playoff games
(few, high stakes) or regular season games (many, noisier)? That is really a
question about statistical power, so rather than guess I simulate it.

Setup mirrors the real model: a logistic regression where the win probability
depends on a strength difference plus one style-interaction term. I vary the
true size of the style effect and the sample size, then ask how often the
interaction comes out significant.
"""
import numpy as np
from scipy import stats

SEED = 6740
rng = np.random.default_rng(SEED)

# roughly what each design would give me, over 26 seasons
SAMPLES = {
    "playoff series only":        390,
    "playoff games only":       1_680,
    "one regular season":       1_230,
    "regular season, 26 yrs":  31_980,
}

# style effect sizes in logit units. 0.20 shifts a coin-flip game to about 55%,
# which is roughly the size of home court advantage, so it is a sensible
# "clearly matters" benchmark
EFFECTS = [0.05, 0.10, 0.20, 0.40]
TRIALS = 400
ALPHA = 0.05


def one_trial(n, gamma):
    """Simulate n games, fit the model, return the p-value on the style term."""
    strength = rng.normal(0, 1, n)          # difference in team quality
    style = rng.normal(0, 1, n)             # style interaction term
    logit = 0.6 * strength + gamma * style  # 0.6 is a realistic strength effect
    y = rng.random(n) < 1 / (1 + np.exp(-logit))

    X = np.column_stack([np.ones(n), strength, style])
    # plain Newton steps for logistic regression
    b = np.zeros(3)
    for _ in range(25):
        p = 1 / (1 + np.exp(-(X @ b)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (y - p))
        except np.linalg.LinAlgError:
            return 1.0
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-(X @ b)))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    se = np.sqrt(cov[2, 2])
    z = b[2] / se
    return 2 * (1 - stats.norm.cdf(abs(z)))


def main():
    print("Chance of detecting a style effect at the 5% level")
    print("(each cell is the share of 400 simulated studies that found it)\n")
    head = f"{'design':<26}" + "".join(f"{'g=' + format(e, '.2f'):>10}" for e in EFFECTS)
    print(head)
    print("-" * len(head))
    for label, n in SAMPLES.items():
        row = f"{label:<26}"
        for g in EFFECTS:
            hits = sum(one_trial(n, g) < ALPHA for _ in range(TRIALS))
            row += f"{hits / TRIALS * 100:>9.0f}%"
        print(row)

    print("\nRule of thumb: below about 80% you are likely to miss a real effect")
    print("and report a false null.\n")

    # flip it round: what is the smallest effect each design can reliably catch?
    print("Smallest style effect detectable with 80% power:")
    for label, n in SAMPLES.items():
        lo, hi = 0.01, 1.5
        for _ in range(12):                 # bisection on the effect size
            mid = (lo + hi) / 2
            power = sum(one_trial(n, mid) < ALPHA for _ in range(200)) / 200
            if power < 0.80:
                lo = mid
            else:
                hi = mid
        pct = 100 / (1 + np.exp(-hi)) - 50   # express as a win-prob shift
        print(f"  {label:<26} gamma = {hi:.3f}   (shifts a 50-50 game by {pct:+.1f} points)")


if __name__ == "__main__":
    main()
