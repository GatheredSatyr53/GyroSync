import argparse
from math import tau

from scipy.integrate import solve_ivp

from analysis.rotation_number import rotation_number
from models.biharmonic import BiharmonicModel
from operators.integral_flow import square_wave_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the integral flow with direct ODE integration.")
    parser.add_argument("--omega", type=float, default=253.0, help="Detuning in Hz")
    parser.add_argument("--drive", type=float, default=6000.0, help="Drive amplitude in Hz")
    parser.add_argument("--coupling", type=float, default=300.0, help="First harmonic in Hz")
    parser.add_argument("--second", type=float, default=100.0, help="Second harmonic in Hz")
    parser.add_argument("--period", type=float, default=0.004, help="Drive period in seconds")
    parser.add_argument("--periods", type=int, default=100, help="Measured periods after transient")
    parser.add_argument("--transient", type=int, default=20, help="Discarded periods")
    args = parser.parse_args()
    if args.periods < 1 or args.transient < 0:
        parser.error("--periods must be positive and --transient must be nonnegative")

    model = BiharmonicModel(
        tau * args.omega, tau * args.drive, tau * args.coupling, args.period, tau * args.second,
    )
    integral_map = square_wave_map(model.drifts, model.omega_l, model.omega_2, model.period)

    def ode_map(phi: float) -> float:
        for drift in model.drifts:
            solution = solve_ivp(
                lambda _, y: [model.velocity(y[0], drift)],
                (0, model.period / 2), [phi], method="DOP853", rtol=2e-11, atol=2e-12,
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            phi = float(solution.y[0, -1])
        return phi

    phases = (0, tau / 4, tau / 2, 3 * tau / 4)
    phase_error = max(abs(integral_map(phi) - ode_map(phi)) for phi in phases)
    integral = rotation_number(integral_map, args.periods, args.transient).rho
    reference = rotation_number(ode_map, args.periods, args.transient).rho
    print(f"Max one-period phase error: {phase_error:.3g} rad")
    print(f"Integral flow: {integral:.12g} turns/period")
    print(f"DOP853:        {reference:.12g} turns/period")
    print(f"Absolute difference: {abs(integral - reference):.3g}")


if __name__ == "__main__":
    main()
