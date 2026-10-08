#!/usr/bin/env python3
"""Run all 4 Stage 2 models on product-name v3 data."""

from compare_all_models_v3 import ComparisonConfig, run_comparison


def main() -> None:
    config = ComparisonConfig(
        data_dir=__import__("pathlib").Path("data/product_name_mtl_v3"),
        results_dir=__import__("pathlib").Path("results/review2/product_name"),
        plots_dir=__import__("pathlib").Path("plots/review2/product_name"),
        cache_dir=__import__("pathlib").Path("data/cache/review2_product_name"),
        existing_enhanced_results=__import__("pathlib").Path(
            "results/review2/product_name/_no_reuse_.json"
        ),
        stage1_model_path=__import__("pathlib").Path("models/stage1_product_name_mlp.pkl"),
        chart_title="Stage 2 Model Comparison — Product Names on v3 Data (Test Set)",
        preprocessing_label=(
            "v3 product names — word trigrams (1,3) + ingredient_count + extended nutrition"
        ),
        input_mode="product_name",
    )
    run_comparison(config, skip_labse=False)


if __name__ == "__main__":
    main()
