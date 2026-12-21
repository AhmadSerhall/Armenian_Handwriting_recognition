<!-- Ahmad Serhal and Melissa Karakouzian -->
# Error Analysis: knn

- Evaluated samples: 5040
- Incorrect top-1 predictions: 3395
- Correct class in top 3: 2657
- Correct in top 3 but not top 1: 1012

## Most frequently confused pairs

| True class | Predicted class | Count |
| --- | --- | ---: |
| 13: Ծ | 36: Օ | 60 |
| 22: Շ | 36: Օ | 42 |
| 12: Խ | 10: Ի | 40 |
| 7: Ը | 11: Լ | 39 |
| 8: Թ | 32: Ր | 37 |
| 10: Ի | 15: Հ | 33 |
| 0: Ա | 29: Ս | 30 |
| 18: Ճ | 11: Լ | 30 |
| 1: Բ | 32: Ր | 29 |
| 30: Վ | 11: Լ | 27 |

## Lowest per-character accuracy

| Class | Accuracy |
| --- | ---: |
| Ջ | 0.0938 |
| Ճ | 0.0949 |
| Զ | 0.1293 |
| Թ | 0.1324 |
| Ձ | 0.1591 |
| Ղ | 0.1667 |
| Խ | 0.1704 |
| Գ | 0.1739 |
| Ա | 0.1797 |
| Ծ | 0.1871 |
