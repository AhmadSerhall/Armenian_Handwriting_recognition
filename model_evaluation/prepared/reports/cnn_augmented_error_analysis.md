<!-- Ahmad Serhal and Melissa Karakouzian -->
# Error Analysis: cnn_augmented

- Evaluated samples: 5040
- Incorrect top-1 predictions: 1570
- Correct class in top 3: 4432
- Correct in top 3 but not top 1: 962

## Most frequently confused pairs

| True class | Predicted class | Count |
| --- | --- | ---: |
| 12: Խ | 10: Ի | 53 |
| 16: Ձ | 27: Ջ | 38 |
| 33: Ց | 20: Յ | 34 |
| 0: Ա | 29: Ս | 28 |
| 30: Վ | 11: Լ | 27 |
| 3: Դ | 10: Ի | 23 |
| 13: Ծ | 36: Օ | 23 |
| 15: Հ | 10: Ի | 22 |
| 18: Ճ | 20: Յ | 22 |
| 32: Ր | 10: Ի | 22 |

## Lowest per-character accuracy

| Class | Accuracy |
| --- | ---: |
| Ռ | 0.3043 |
| Ձ | 0.3712 |
| Ճ | 0.4015 |
| Ց | 0.4924 |
| Խ | 0.5185 |
| Տ | 0.5214 |
| Ո | 0.5484 |
| Ա | 0.5625 |
| Ժ | 0.5639 |
| Ղ | 0.6061 |
