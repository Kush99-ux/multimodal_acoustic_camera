# MANUAL SCRIPT (builds Acoular steering matrices; no assertions): run with
#     python -m test.test_precompute
# It is excluded from automated test discovery (see test/README.md); the
# body is wrapped in main() so importing this module has no side effects.


def main() -> None:
    from acoustic.steering import SteeringFactory

    factory = SteeringFactory()

    print("Grid shape:", factory.grid_shape())
    print("Number of frequencies:", len(factory.get_frequencies()))

    factory.precompute_matrices()

    print("Cache size:", factory.cache_size())

    # Test one frequency
    A = factory.get_matrix(1000.0)

    print("Steering matrix shape:", A.shape)
    print("Matrix dtype:", A.dtype)


if __name__ == "__main__":
    main()
