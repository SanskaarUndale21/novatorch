# nn/loss/

Loss modules. All of them take `(prediction, target)` and return a scalar tensor
unless `reduction = "none"`.

## `loss.h`

| Module | Target | Notes |
| --- | --- | --- |
| `MSELoss(reduction = "mean")` | float, same shape | `mean((pred - target)^2)` |
| `L1Loss(reduction = "mean")` | float, same shape | `mean(abs(pred - target))` |
| `CrossEntropyLoss(label_smoothing = 0, ignore_index = -100, reduction = "mean")` | int32 class ids | takes raw logits `[..., C]`; fuses log-softmax with NLL |
| `NLLLoss(ignore_index = -100, reduction = "mean")` | int32 class ids | takes log-probabilities (`ops::log_softmax` output) |
| `BCEWithLogitsLoss(reduction = "mean")` | float 0/1, same shape | numerically stable form: `max(x,0) - x*t + log(1 + exp(-abs(x)))` |

`reduction` is `"mean"`, `"sum"` or `"none"` (`"none"` is not available for the
class-index losses).

## Details worth knowing

- **Pass logits, not probabilities.** `CrossEntropyLoss` applies log-softmax
  internally. Feeding it softmax output computes the wrong loss.
- **Targets must be int32.** `nt.tensor(np.array([...], dtype=np.int64))`
  converts automatically; the data loaders already produce int32 labels.
- **`ignore_index`** rows contribute nothing to the loss and are excluded from
  the mean denominator, which is what makes padded language-model batches
  correct.
- **Label smoothing** mixes in the uniform distribution:
  `(1 - eps) * NLL + eps * mean(-log p)`.
- The backward pass writes `dlogits` directly from the saved log-probabilities
  and targets in a single kernel, rather than differentiating the log-softmax
  and the gather separately.

## Usage

```cpp
nn::CrossEntropyLoss criterion;
Tensor loss = criterion.forward(logits, targets);   // or criterion(logits, targets)
loss.backward();
```
