# Unit 42 incident-pair casebook

This file indexes 12 page/video pairs explicitly described in Unit 42's report, [The Emerging Dynamics of Deepfake Scam Campaigns on the Web](https://unit42.paloaltonetworks.com/dynamics-of-deepfake-scams/). The report states that these pages used the corresponding AI-manipulated videos to promote scams. The report establishes scam/deepfake use; it does not establish that each page was a credential-phishing page.

## What this file is

- A source-derived incident registry for prioritizing research collection and annotation.
- URLs are deliberately defanged (`hxxps`, `[.]`) to avoid accidental navigation.
- Labels reflect what Unit 42 reported; this is not a dataset of independently verified raw media or a model-ready benchmark.
- The reported page category is a scam subtype. `page_phishing_ground_truth` is explicitly not established by the report and must not be inferred from a scam label.

## What it is not

- It is not suitable for fitting a fusion model, selecting a threshold, or reporting ROC-AUC/F1.
- The listed web infrastructure may have changed or expired. Do not automatically visit or fetch these URLs.
- It does not establish that every page's sensitive-action element is visible in a recovered copy.

## How to promote a case into an evaluation record

1. Recover the page and the exact media from a lawful archive, an authorized incident-response source, or a separately documented research collection. Record source, timestamp, hashes, and retrieval rights.
2. Verify that the recovered media is the one embedded or linked on the captured page. Record `sample_id`, `media_id`, page and media hashes, and campaign/source groups.
3. Have two annotators independently label the page subtype (credential phishing, investment scam, giveaway fraud, other), media manipulation, media-to-claim relation, and relation between media and each action. Adjudicate disagreements and record agreement.
4. Add only complete records to the evaluation manifest. Split by campaign, domain infrastructure, media hash/source identity, and generator. Keep this Unit 42 source group entirely external unless new independent campaign groups are collected.
5. Evaluate paired page-level predictions and counterfactual media swaps. Do not report metrics from report-derived labels alone.

The incident report is useful evidence that the task occurs in the wild and supplies concrete page/media pairs. It is not a substitute for a reproducible paired benchmark.
