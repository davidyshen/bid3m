import argparse
import os
import pandas as pd

from bid3m import spatial_block_cv


def main():
    parser = argparse.ArgumentParser(
        description="Run spatial block cross-validation for BID3M on site-level data."
    )
    parser.add_argument("--y-pa", required=True, help="Path to PA species matrix CSV.")
    parser.add_argument("--x-pa", required=True, help="Path to PA environmental predictors CSV.")
    parser.add_argument("--coords", required=True, help="Path to PA site coordinates CSV (x, y) for spatial blocking.")
    parser.add_argument(
        "--spatial-model",
        action="store_true",
        help="Also pass coordinates as coords_pa to fit the HSGP spatial autocorrelation term.",
    )
    parser.add_argument("--y-po", default=None, help="Optional path to PO observations CSV.")
    parser.add_argument("--x-po", default=None, help="Optional path to PO environmental predictors CSV.")
    parser.add_argument("--bias-po", default=None, help="Optional path to PO bias covariate CSV.")
    parser.add_argument("--bg-po", default=None, help="Optional path to PO background points CSV.")
    parser.add_argument("--coords-po", default=None, help="Optional path to PO coordinates CSV (x/y or lon/lat).")
    parser.add_argument("--coords-bg", default=None, help="Optional path to background coordinates CSV (x/y or lon/lat).")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of spatial CV folds.")
    parser.add_argument("--block-size", type=float, default=25000.0, help="Spatial block size (in coordinate units).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for block assignment.")
    parser.add_argument("--model-type", default="gaussian", choices=["gaussian", "linear", "bnn"])
    parser.add_argument("--num-factors", type=int, default=5)
    parser.add_argument("--method", default="svi", choices=["svi", "mcmc"])
    parser.add_argument("--num-iterations", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--pred-batch-size", type=int, default=256, help="Chunk size for prediction evaluation.")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--pa-weight", type=float, default=None, help="Optional PA likelihood weight (e.g. 0.5).")
    parser.add_argument("--po-weight", type=float, default=None, help="Optional PO likelihood weight (e.g. 0.5).")
    parser.add_argument("--out-dir", default="validation/outputs", help="Output directory for CSV results.")
    args = parser.parse_args()

    y_pa = pd.read_csv(args.y_pa, index_col=0)
    x_pa = pd.read_csv(args.x_pa, index_col=0)
    coords = pd.read_csv(args.coords, index_col=0)

    y_po = pd.read_csv(args.y_po) if args.y_po else None
    x_po = pd.read_csv(args.x_po, index_col=0) if args.x_po else None
    bias_po = pd.read_csv(args.bias_po, index_col=0) if args.bias_po else None
    bg_po = pd.read_csv(args.bg_po, index_col=0) if args.bg_po else None
    coords_po = pd.read_csv(args.coords_po, index_col=0) if args.coords_po else None
    coords_bg = pd.read_csv(args.coords_bg, index_col=0) if args.coords_bg else None

    cv_kwargs = {
        "model_type": args.model_type,
        "num_factors": args.num_factors,
        "method": args.method,
        "cuda": args.cuda,
        "num_iterations": args.num_iterations,
    }
    if args.batch_size is not None:
        cv_kwargs["batch_size"] = args.batch_size
    if args.pa_weight is not None and args.po_weight is not None:
        cv_kwargs["pa_po_weight"] = [args.pa_weight, args.po_weight]

    results = spatial_block_cv(
        y_pa=y_pa,
        x_pa=x_pa,
        coords=None if args.spatial_model else coords,
        coords_pa=coords if args.spatial_model else None,
        y_po=y_po,
        x_po=x_po,
        bias_po=bias_po,
        bg_po=bg_po,
        coords_po=coords_po,
        coords_bg=coords_bg,
        n_folds=args.n_folds,
        block_size=args.block_size,
        seed=args.seed,
        pred_batch_size=args.pred_batch_size,
        **cv_kwargs,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    results["per_species_oof"].to_csv(os.path.join(args.out_dir, "cv_per_species.csv"), index=False)
    results["fold_summaries"].to_csv(os.path.join(args.out_dir, "cv_fold_summaries.csv"), index=False)
    pd.DataFrame([results["overall_summary"]]).to_csv(
        os.path.join(args.out_dir, "cv_overall_summary.csv"), index=False
    )
    results["calibration"].to_csv(
        os.path.join(args.out_dir, "cv_calibration_deciles.csv"), index=False
    )
    if "po_boyce_oof" in results:
        results["po_boyce_oof"].to_csv(
            os.path.join(args.out_dir, "cv_po_boyce.csv"), index=False
        )

    print(f"Saved spatial block CV results to '{os.path.abspath(args.out_dir)}'.")


if __name__ == "__main__":
    main()
