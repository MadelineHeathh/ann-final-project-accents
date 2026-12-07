| Model | All sentences: Balanced accuracy | All sentences: Speaker-level accuracy | All sentences: Macro F1 | SA sentences only: Balanced accuracy | SA sentences only: Speaker-level accuracy | SA sentences only: Macro F1 |
|---|--:|--:|--:|--:|--:|--:|
| Majority class | 14.3 [14.3, 14.3] | 16.6 [10.8, 22.9] | 4.1 [2.8, 5.3] | 14.3 [14.3, 14.3] | 16.6 [10.8, 22.9] | 4.1 [2.8, 5.3] |
| MFCC + Logistic Regression | **18.1 [14.7, 21.4]** | **19.7 [14.0, 25.5]** | **16.8 [13.6, 19.7]** | 18.3 [12.9, 23.9] | **21.0 [14.6, 27.4]** | 17.8 [12.8, 22.5] |
| MFCC + SVM | 16.1 [12.6, 19.7] | 18.5 [12.7, 24.8] | 13.9 [10.9, 16.7] | 13.0 [11.2, 14.6] | 13.4 [8.3, 18.5] | 3.8 [2.4, 5.2] |
| CNN only | 15.0 [10.8, 19.3] | 18.5 [12.7, 24.8] | 12.8 [9.4, 15.6] | 13.8 [9.8, 18.0] | 14.0 [8.9, 19.7] | 9.7 [6.4, 12.6] |
| CNN + Transformer | 15.9 [13.1, 18.8] | 17.8 [12.1, 23.6] | 15.4 [12.4, 18.2] | **20.9 [15.9, 26.5]** | **21.0 [15.3, 26.8]** | **20.6 [15.4, 25.2]** |

Test set, percent, 95% speaker-bootstrap CI in brackets; best per column in bold. Chance balanced accuracy is 14.3%.
