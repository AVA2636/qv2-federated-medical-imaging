# qV4 design

qV4 extends the dataset-agnostic qV3 controller without changing its audit
unit detection, utility guards, trust region, or client-count-adaptive cap.

It addresses a conflict observed on three-site fundus data: paper EA can be
dominated by a strong site, while the primary fairness goal is to improve the
weakest site. qV4 compares the signed paper-EA and best-to-worst range
directions at every accepted audit:

- when the directions agree and paper EA is weak-site dominated, use the
  balanced range/paper-EA mixture;
- when the directions conflict or paper EA is strong-site dominated, increase
  the range share, which directly prioritizes the weakest site;
- smooth the adaptive share with an EMA to prevent round-to-round switching;
- use the same adaptive mixture in aggregation and rollback scoring.

Defaults fix the balanced range share at 0.5, the maximum conflict range share
at 0.9, and EMA decay at 0.8. Overall and Worst-site Dice guards remain hard
constraints. qV4 is a candidate and does not replace locked qV2 until formal
multi-dataset experiments validate it.
