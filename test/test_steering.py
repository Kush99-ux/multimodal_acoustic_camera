# MANUAL SCRIPT (prints Acoular steering objects; no assertions): run with
#     python -m test.test_steering
# It is excluded from automated test discovery (see test/README.md); the
# body is wrapped in main() so importing this module has no side effects.


def main() -> None:
    from acoustic.steering import SteeringFactory

    factory = SteeringFactory()

    print("Microphone geometry:")
    print(factory.get_microphone_geometry())

    print()

    print("Grid shape:", factory.grid_shape())

    print()

    print("Frequencies:")
    print(factory.get_frequencies())

    print()

    print("Steering vector object:")
    print(factory.get_steering_vector())


if __name__ == "__main__":
    main()
