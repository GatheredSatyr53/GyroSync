import argparse
from math import ceil, tau

from analysis.rotation_number import rotation_number
from models.adler import AdlerModel
from operators.integral_flow import square_wave_map
from operators.mobius import gyro_rotation_number_u


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Adler rotation numbers.")
    parser.add_argument("--omega", type=float, default=253.0, help="Detuning in Hz")
    parser.add_argument("--drive", type=float, default=6000.0, help="Drive amplitude in Hz")
    parser.add_argument("--coupling", type=float, default=300.0, help="Coupling in Hz")
    parser.add_argument("--period", type=float, default=0.004, help="Drive period in seconds")
    parser.add_argument("--periods", type=int, default=100, help="Total periods including transient")
    args = parser.parse_args()
    if args.periods < 1:
        parser.error("--periods must be positive")

    model = AdlerModel(tau * args.omega, tau * args.drive, tau * args.coupling, args.period)
    advance = square_wave_map(model.drifts, model.omega_l, 0.0, model.period)
    transient = round(0.2 * args.periods)
    integral = rotation_number(advance, args.periods - transient, transient).rho
    # The Mobius routine unwraps principal increments, so keep each below pi.
    max_speed = max(map(abs, model.drifts)) + abs(model.omega_l)
    substeps = max(1, ceil(max_speed * model.period / tau) + 1)
    # The existing generator uses +OmegaL * sin(phi).
    mobius = gyro_rotation_number_u(
        model.omega_b, model.period, -model.omega_l, model.omega, args.periods, K=substeps,
    )
    print(f"Integral flow: {integral:.12g} turns/period")
    print(f"Mobius map:    {mobius:.12g} turns/period")
    print(f"Absolute difference: {abs(integral - mobius):.3g}")


if __name__ == "__main__":
    main()
