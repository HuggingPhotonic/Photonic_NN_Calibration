from experiments.reproduction.run_representative_calibration import (
    run_representative_calibration,
)


def test_representative_calibration_reduces_held_out_error() -> None:
    metrics = run_representative_calibration()

    assert metrics["jacobian_rank"] == metrics["n_latent_parameters"]
    assert (
        metrics["held_out_mse_after_control"]
        < metrics["held_out_mse_before_control"]
    )
