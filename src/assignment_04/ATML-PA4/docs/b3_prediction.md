# B3 Prediction

These predictions compare the B3 hybrid, with two local-window heads (window size 32) and two linear-attention heads per layer, against the four-head linear-attention baseline on MQAR at K=16.

## Near queries

I expect higher accuracy than the linear baseline. Local attention can access recent key-value associations individually, whereas linear attention combines them into summaries that may make specific associations harder to retrieve. This may help when the relevant association is within the local window. However, not every near query falls within the 32-position window, so the benefit may vary with distance.

## Far queries

I expect lower accuracy than the linear baseline. The relevant associations in far queries are beyond the local-only reach of the two-layer model. The hybrid must rely on its linear-summary path to carry this information across the required distance, but it has only two linear heads instead of four. I expect this reduction to make distant associations harder to retrieve.

## Mixed queries

I expect higher accuracy than the linear baseline. The hybrid combines direct access to recent associations with summaries that can retain information from farther back. My prediction assumes that the gains on nearby associations will outweigh any losses on distant associations. The outcome is measured by correct retrieval of associated values, rather than the quality of a general text response.

## Uncertainty

My prediction depends on local access improving retrieval enough to compensate for having fewer linear heads. In MQAR, the relevant association is deliberately placed at different distances; recent tokens are not necessarily the most relevant. If the local heads fail to learn useful retrieval, or the loss of linear-summary capacity causes larger errors on distant queries, the expected overall improvement may not occur.
