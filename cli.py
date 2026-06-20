"""Command-line interface for Time Series LSTM — 5 forecasting modes."""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Time Series LSTM Toolkit — 5-in-1 forecasting"
    )
    subparsers = parser.add_subparsers(dest="command", help="Forecasting mode")

    # Univariate
    univar = subparsers.add_parser("univariate", help="Single-series forecasting")
    univar.add_argument("--lags", type=int, default=18)
    univar.add_argument("--units", type=int, default=36)
    univar.add_argument("--epochs", type=int, default=200)

    # Multivariate
    multivar = subparsers.add_parser("multivariate", help="Multi-series forecasting")
    multivar.add_argument("--data", type=str, default="data/raw/avocado.csv")

    # Probabilistic
    prob = subparsers.add_parser("probabilistic", help="Forecasting with confidence intervals")
    prob.add_argument("--future", type=int, default=13)
    prob.add_argument("--dynamic", action="store_true", help="Use dynamic intervals")

    # Transfer learning
    transfer = subparsers.add_parser("transfer", help="Transfer learning to new series")
    transfer.add_argument("--series", type=str, default="CANWSCNDW01STSAM")
    transfer.add_argument("--future", type=int, default=24)

    args = parser.parse_args()

    if args.command == "univariate":
        print("Univariate forecasting — see notebooks/ for full example")
        print(f"Params: lags={args.lags}, units={args.units}, epochs={args.epochs}")

    elif args.command == "multivariate":
        print("Multivariate forecasting — see notebooks/ for full example")
        print(f"Data: {args.data}")

    elif args.command == "probabilistic":
        mode = "dynamic" if args.dynamic else "static"
        print(f"Probabilistic forecasting ({mode}) — see notebooks/ for full example")
        print(f"Future periods: {args.future}")

    elif args.command == "transfer":
        print("Transfer learning — see notebooks/ for full example")
        print(f"Series: {args.series}, future periods: {args.future}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()