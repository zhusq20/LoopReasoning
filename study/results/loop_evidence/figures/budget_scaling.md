# Loop depth and written reasoning budget on GSM8K

Complete numerical answer accuracy on the same 128 GSM8K questions at each depth and draft budget. Each depth generates its own greedy draft. In the paired control, dot tokens replace the draft one for one before the model completes the answer.

Depth-specific drafts can end before the cap. Both panels use the same forced answer prefix and allow up to 16 answer tokens. Draft lengths exclude the question, channel markers, answer and stop token. At a budget of 192, three and five loops both solve 111 questions. Their matched dot controls solve 65 and 60.

Designed for a two-column span of 6.7 inches.
