# Choose a quantization workflow

| Constraint                       | Start here                                                              | Check before shipping                                      |
| -------------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------- |
| Representative data, no training | [Calibrate and fit GPTQ](calibration-and-ptq.md)                        | Evaluate on disjoint records                               |
| Further training is possible     | [Prepare and project weights](../tutorials/train-an-int4-projection.md) | Inspect trainable leaves and quantizer health              |
| Storage budget                   | [Pack, shard and export](storage-and-export.md)                         | Count scales, padding and metadata                         |
| Low-precision products           | [Select a compute policy](low-precision-compute.md)                     | Compare decoded operands, then qualify hardware separately |
