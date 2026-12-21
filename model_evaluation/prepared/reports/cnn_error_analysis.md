<!-- Ahmad Serhal and Melissa Karakouzian -->
# Error Analysis: cnn

- Evaluated samples: 5040
- Incorrect top-1 predictions: 976
- Correct class in top 3: 4756
- Correct in top 3 but not top 1: 692

## Most frequently confused pairs

| True class | Predicted class | Count |
| --- | --- | ---: |
| 27: Ջ | 16: Ձ | 50 |
| 0: Ա | 29: Ս | 23 |
| 16: Ձ | 27: Ջ | 22 |
| 28: Ռ | 23: Ո | 22 |
| 1: Բ | 3: Դ | 17 |
| 12: Խ | 10: Ի | 17 |
| 8: Թ | 32: Ր | 15 |
| 28: Ռ | 24: ՈՒ | 14 |
| 9: Ժ | 20: Յ | 12 |
| 34: Փ | 0: Ա | 12 |

## Lowest per-character accuracy

| Class | Accuracy |
| --- | ---: |
| Ջ | 0.3828 |
| Ռ | 0.5580 |
| Բ | 0.6769 |
| Ա | 0.7031 |
| Ձ | 0.7045 |
| Թ | 0.7132 |
| Ց | 0.7348 |
| Փ | 0.7372 |
| Հ | 0.7429 |
| Ժ | 0.7519 |
