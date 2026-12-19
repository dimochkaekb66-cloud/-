from pathlib import Path
import tempfile

from bro_ai import _bro_native


def main():
    text = ("Привет, мир! BRO AI учится на собственном тексте.\n" * 60)
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "native_test.pt"
        seen = []

        steps, loss = _bro_native.train_model(
            text,
            str(checkpoint),
            8,
            lambda step, total, smooth, validation: seen.append(step),
            lambda: False,
        )

        assert steps == 8, f"Expected 8 steps, got {steps}"
        assert checkpoint.is_file(), "Native engine did not save its checkpoint"
        assert seen, "Native progress callback was not called"

        model = _bro_native.load_model(str(checkpoint))
        answer = _bro_native.generate(model, "Привет", 12, 0.8, 20)
        assert isinstance(answer, str), "Native generation did not return text"

        print("Native C++ engine smoke test passed")
        print(f"Steps: {steps}; smoothed loss: {loss:.4f}")
        print(f"Generated UTF-8 characters: {len(answer)}")


if __name__ == "__main__":
    main()
