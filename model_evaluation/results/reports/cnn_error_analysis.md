<!-- Ahmad Serhal and Melissa Karakouzian -->
# Error Analysis: cnn

- Evaluated samples: 5043
- Incorrect top-1 predictions: 357
- Correct class in top 3: 4970
- Correct in top 3 but not top 1: 284

## Most frequently confused pairs

| True class | Predicted class | Count |
| --- | --- | ---: |
| 16: Ձ-Ts | 27: Ջ-Ch | 43 |
| 27: Ջ-Ch | 16: Ձ-Ts | 16 |
| 20: Յ-Y | 33: Ց-Ts | 9 |
| 13: Ծ-Dz | 36: Օ-O | 8 |
| 27: Ջ-Ch | 5: Զ-Z | 6 |
| 28: Ռ-R | 23: Ո-O | 6 |
| 33: Ց-Ts | 30: Վ-V | 6 |
| 1: Բ-P | 10: Ի-I | 5 |
| 3: Դ-T | 10: Ի-I | 5 |
| 7: Ը-Eh | 22: Շ-Sh | 5 |

## Lowest per-character accuracy

| Class | Accuracy |
| --- | ---: |
| Ձ-Ts | 0.6212 |
| Ջ-Ch | 0.7891 |
| Ռ-R | 0.8613 |
| Ծ-Dz | 0.8921 |
| Ց-Ts | 0.8939 |
| Դ-T | 0.8960 |
| Խ-Kh | 0.8963 |
| Յ-Y | 0.9048 |
| Բ-P | 0.9154 |
| Ր-R | 0.9197 |
