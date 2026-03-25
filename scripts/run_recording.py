#!/usr/bin/env python3
"""CLI for recording features (curvatures, entropies, etc.)."""
import argparse
from repr_uncertainty.config import RecordingConfig
from repr_uncertainty.recording.recorder import FeatureRecorder


def main():
    parser = argparse.ArgumentParser(description="Record features from transformer models")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--data-name", type=str, required=True)
    parser.add_argument("--features", nargs="+", default=["curvatures", "entropies", "surprisals"],
                        help="Features to record (curvatures, entropies, surprisals, distances, magnitudes, means)")
    parser.add_argument("--num-samples", type=int, default=None)
    args = parser.parse_args()

    if args.config:
        cfg = RecordingConfig.from_yaml(args.config)
    else:
        cfg = RecordingConfig()

    recorder = FeatureRecorder(cfg)

    feature_methods = {
        "curvatures": recorder.save_curvatures,
        "entropies": recorder.save_entropies,
        "surprisals": recorder.save_surprisals,
        "distances": recorder.save_distances,
        "magnitudes": recorder.save_magnitudes,
        "means": recorder.save_means,
    }

    for feature in args.features:
        if feature not in feature_methods:
            print(f"Unknown feature: {feature}. Available: {list(feature_methods.keys())}")
            continue
        print(f"\nRecording {feature}...")
        feature_methods[feature](args.model_name, args.data_name, num_samples=args.num_samples)

    print("\nRecording complete!")


if __name__ == "__main__":
    main()
