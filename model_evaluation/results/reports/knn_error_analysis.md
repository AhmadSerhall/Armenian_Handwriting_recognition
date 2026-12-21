<!-- Ahmad Serhal and Melissa Karakouzian -->
# Error Analysis: knn

- Evaluated samples: 5043
- Incorrect top-1 predictions: 2820
- Correct class in top 3: 3177
- Correct in top 3 but not top 1: 954

## Most frequently confused pairs

| True class | Predicted class | Count |
| --- | --- | ---: |
| 13: Ծ-Dz | 36: Օ-O | 60 |
| 0: Ա-A | 29: Ս-S | 48 |
| 22: Շ-Sh | 36: Օ-O | 42 |
| 12: Խ-Kh | 10: Ի-I | 32 |
| 15: Հ-H | 10: Ի-I | 32 |
| 7: Ը-Eh | 11: Լ-L | 31 |
| 10: Ի-I | 15: Հ-H | 29 |
| 8: Թ-T | 32: Ր-R | 28 |
| 1: Բ-P | 32: Ր-R | 27 |
| 16: Ձ-Ts | 27: Ջ-Ch | 27 |

## Lowest per-character accuracy

| Class | Accuracy |
| --- | ---: |
| Զ-Z | 0.1538 |
| Շ-Sh | 0.2230 |
| Ջ-Ch | 0.2266 |
| Ա-A | 0.2344 |
| Ռ-R | 0.2409 |
| Ղ-Gh | 0.2652 |
| Ծ-Dz | 0.2806 |
| Ճ-J | 0.2826 |
| Դ-T | 0.2960 |
| Ձ-Ts | 0.3106 |
