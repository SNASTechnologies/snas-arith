# Experiment Log

## ADD-2-disjoint-5k

Date: 2026-07-08

Goal: Test whether a tiny decoder-only transformer can learn 2-digit reversed addition on a disjoint train/val/test split.

Dataset:
- Operation: ADD
- Digit width: 2
- Total possible ordered examples: 10,000
- Train: 8,000
- Validation: 1,000
- Test: 1,000
- Reversed digits: yes
- Split seed: 123

Model:
- Parameters: 405,504
- Layers: 2
- d_model: 128
- Heads: 4
- d_mlp: 512

Training:
- Steps: 5,000
- Batch size: 256
- Learning rate: 3e-4
- Optimizer: AdamW
- Device: RTX 4090

Observation:
- Loss plateaued around 0.5 until about step 1,000.
- Loss then rapidly collapsed.
- Final validation loss: approximately 0.0000.

Evaluation:
- Test exact accuracy: 1000/1000 = 100%
- EOS rate: 1000/1000 = 100%

Conclusion:
The model learned 2-digit reversed addition well enough to generalize to held-out operand pairs.

## ADDSUB-2-disjoint-5k

Goal: Test whether one tiny decoder-only transformer can jointly learn 2-digit reversed addition and subtraction.

Dataset:
- ADD train: 8,000
- SUB train: 4,000
- Combined train: 12,000
- Combined validation: 1,500
- Combined test: 1,500
- Reversed digits: yes

Model:
- Parameters: 405,504
- Layers: 2
- d_model: 128
- Heads: 4
- d_mlp: 512

Training:
- Steps: 5,000
- Batch size: 256
- Learning rate: 3e-4
- Optimizer: AdamW

Evaluation:
- Combined ADD/SUB exact accuracy: 1500/1500 = 100%
- ADD-only exact accuracy: 1000/1000 = 100%
- SUB-only exact accuracy: 500/500 = 100%
- EOS rate: 100%

Conclusion:
The model jointly learned 2-digit reversed addition and subtraction and generalized perfectly to held-out operand pairs for both operations.
