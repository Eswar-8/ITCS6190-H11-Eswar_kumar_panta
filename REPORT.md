# Hands-on L11: Report

**Name:** Eswar Kumar Panta
**Student ID:** 801505751
**Email:** epanta@charlotte.edu

---

## Seed and commands

Seed used (your student ID): 801505751

I ran everything in a GitHub Codespace, so I used the Codespaces compose file (step 2 of the
README). The only deviation from the README is the numpy installation described under
"Problems and fixes": the `apache/spark:4.2.0` image has no usable numpy, which `pyspark.ml`
needs.

```bash
docker compose -f docker-compose.codespaces.yml up -d

# fix for the numpy errors (see Problems and fixes), in all three containers
for c in spark-master spark-worker-1 spark-worker-2; do
  docker exec -u root $c pip install --upgrade numpy
done

docker cp main.py spark-master:/opt/spark/work-dir/

docker exec -it spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  /opt/spark/work-dir/main.py task1 /opt/spark/work-dir/shared 801505751

docker exec -it spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  /opt/spark/work-dir/main.py task2 /opt/spark/work-dir/shared 801505751

cat shared-folder/output/task1/metrics/*.csv
head -5 shared-folder/output/task2/predictions/*.csv
find shared-folder/models/full -maxdepth 2

docker compose -f docker-compose.codespaces.yml down
```

---

## Results

### Task 1: baseline and full pipeline

```
seed 801505751: 5747 training rows, 1399 test rows
baseline                         RMSE   157.3   R2  0.320
full                             RMSE   139.6   R2  0.461
+----------------------+---------------+--------+-----+-------------------+
|neighbourhood_cleansed|room_type      |bedrooms|price|prediction         |
+----------------------+---------------+--------+-----+-------------------+
|Bayview               |Entire home/apt|1.0     |130.0|-10.624016657728134|
|Bayview               |Entire home/apt|1.0     |95.0 |120.82319952211765 |
|Bayview               |Private room   |1.0     |45.0 |46.31054666614     |
|Bernal Heights        |Private room   |1.0     |86.0 |42.13237114901858  |
|Bernal Heights        |Private room   |1.0     |100.0|133.87056459109954 |
+----------------------+---------------+--------+-----+-------------------+
saved to /opt/spark/work-dir/shared/models/full
```

My seed gave **5,747 training rows and 1,399 test rows** (7,146 in total), against 5,780 and
1,366 with seed 42. `randomSplit([.8, .2])` does not cut the data at exactly 80 %: it
assigns every row independently to the training or the test set with probability 0.8 / 0.2
using a random number generator seeded with the given seed. Each seed therefore gives
slightly different sizes (and different rows), here 80.4 % / 19.6 %.

### Task 2: scoring with the saved model

```
stages: ['StringIndexerModel', 'OneHotEncoderModel', 'VectorAssembler', 'LinearRegressionModel']
loaded full model                RMSE   139.6   R2  0.461
test rows 1399, predictions written 1397
+----------------------+---------------+--------+-----+----------+
|neighbourhood_cleansed|room_type      |bedrooms|price|prediction|
+----------------------+---------------+--------+-----+----------+
|Bayview               |Entire home/apt|1.0     |130.0|-10.6     |
|Bayview               |Entire home/apt|1.0     |95.0 |120.8     |
|Bayview               |Private room   |1.0     |45.0 |46.3      |
|Bernal Heights        |Private room   |1.0     |86.0 |42.1      |
|Bernal Heights        |Private room   |1.0     |100.0|133.9     |
+----------------------+---------------+--------+-----+----------+
```

The loaded model reproduces the RMSE of task 1 (139.6 / 0.461) exactly, with no training
data and no `fit()`. From the log timestamps, the whole task 2 job took about half a minute
(SparkContext started at 15:42:36, the RMSE was printed shortly after 15:43:02), most of it
cluster start-up and executor registration, not scoring.

---

## Questions

**1. Baseline versus full.** With seed 42 the lecture gets 221.6 / 0.152 for the baseline
and 220.6 / 0.160 for the full pipeline. What did you get, and how much did 97 more
features buy? The price goes from 10 to 10,000 dollars a night (the `summary()` in the
lecture): how does that affect an RMSE measured in dollars, and why do the numbers change
from seed to seed? Name one change to the pipeline you would try first (slides "Running
Example" with the model table, and "Tuning").

With seed 801505751 I got baseline RMSE 157.3 / R2 0.320 and full RMSE 139.6 / R2 0.461. The
full pipeline gained 17.7 dollars of RMSE (about 11 %) and 0.141 of R2, so for my split the
extra features (98 in the feature vector against 1 for the baseline) bought a real
improvement, whereas with seed 42 they bought almost nothing (221.6 to 220.6). That
difference between the two seeds is the point: the price runs from 10 to 10,000 dollars a
night and is strongly right-skewed, and RMSE squares the errors in dollars, so a handful of
very expensive listings in the test set dominate it. Seed 42 puts some extreme listings in
the test set, which inflates RMSE for both models (about 220), and my seed apparently has
fewer (about 140-157). The split decides which outliers are in the test set and which are in
the training set, hence the numbers change from seed to seed, and a difference of 1 dollar
(seed 42) is within that noise. The first change I would try is to predict `log(price)`
instead of `price` (and convert back to dollars to evaluate), which tames the skew; then a
tree-based model (random forest or GBT) tuned with `CrossValidator` and `ParamGridBuilder`,
since the linear model cannot capture interactions such as neighbourhood x room type, and
it sometimes predicts negative prices (e.g. -10.6 for a 130 dollar listing above).

**2. What is in `shared-folder/models/full`?** List its folders (`find shared-folder/models/full
-maxdepth 2`) and say what each holds. Why do we save the PipelineModel rather than the
LinearRegressionModel alone? Which stages of the saved model are fitted models and which
are plain transformers?

```
shared-folder/models/full
shared-folder/models/full/metadata
shared-folder/models/full/stages
shared-folder/models/full/stages/3_LinearRegression_ce6369ad0eb6
shared-folder/models/full/stages/2_VectorAssembler_2e9bcb885b4f
shared-folder/models/full/stages/0_StringIndexer_f9fa276c1a2d
shared-folder/models/full/stages/1_OneHotEncoder_15263d983963
```

- `metadata/`: a JSON file describing the PipelineModel itself (class, Spark version, uid
  and the ordered list of stage uids), plus Spark's `_SUCCESS` and `.crc` files.
- `stages/0_StringIndexer_...`: the fitted StringIndexerModel; holds the label-to-index
  mapping learned from the training set for each of the 7 string columns (`data/`) and its
  parameters (`metadata/`).
- `stages/1_OneHotEncoder_...`: the fitted OneHotEncoderModel; holds the category sizes per
  column (`data/` and `metadata/`).
- `stages/2_VectorAssembler_...`: only `metadata/` (input and output columns); it has nothing
  to learn.
- `stages/3_LinearRegression_...`: the fitted LinearRegressionModel; holds the intercept and
  the coefficients (`data/`) and its parameters (`metadata/`).

The folder numbers give the order of the stages. We save the PipelineModel rather than the
LinearRegressionModel alone because the regression only understands the numeric `features`
vector built by the earlier stages. Without the fitted indexer, encoder and assembler, a
scoring job would have to rebuild the preprocessing by hand, and any difference (category
order, column order, a category count) would silently give wrong predictions. The saved
PipelineModel carries exactly the preprocessing fitted on the training set. The fitted models
are the StringIndexerModel, the OneHotEncoderModel and the LinearRegressionModel; the
VectorAssembler is a plain transformer.

**3. Only transformers at scoring time.** Task 2 ran no `fit()`. Compare the number of
predictions written with the number of test rows: if they differ, where did the rows go,
and which parameter of which stage decides it? What would you have to change in task 2 to
score a stream of listings instead of a Parquet file (slide "Scoring a Stream")?

The test set has 1,399 rows but only 1,397 predictions were written, so 2 rows disappeared.
I checked which ones: one listing has `neighbourhood_cleansed` = "Presidio" and one has
`property_type` = "Timeshare", categories that never occur in my training set, so the
StringIndexerModel learned no index for them. The parameter that decides this is
`handleInvalid="skip"` of the StringIndexer stage: such rows are dropped instead of raising
an error (`"error"`, the default, would crash the job; `"keep"` would put them in an extra
index). In production this means unseen categories silently get no prediction, which a
scoring job has to monitor. To score a stream I would read the listings with
`spark.readStream` (with an explicit schema, since a streaming source needs one) instead of
`spark.read`, apply the same `model.transform(streamDF)` (the loaded PipelineModel does not
change) and write with `writeStream` and a checkpoint location instead of `.write`. The
RMSE would have to be computed on a batch (e.g. in `foreachBatch`), since `RegressionEvaluator`
cannot run on a streaming DataFrame directly.

---

## Problems and fixes

1. Task 1 failed at the import of `pyspark.ml` because the image has no numpy:

   ```
   File "/opt/spark/python/lib/pyspark.zip/pyspark/ml/param/__init__.py", line 32, in <module>
   ModuleNotFoundError: No module named 'numpy'
   ```

   Installing the Ubuntu numpy (1.21.5) was not enough, because it is too old for the pyspark
   shipped in Spark 4.2.0:

   ```
   File "/opt/spark/python/lib/pyspark.zip/pyspark/ml/linalg/__init__.py", line 347, in DenseVector
   TypeError: 'type' object is not subscriptable
   ```

   Fix: `docker exec -u root <container> pip install --upgrade numpy` in `spark-master` and
   both workers (numpy 2.2.6 went to `/usr/local/lib/python3.10/dist-packages`, which comes
   before the old one on the path). The install is lost if the containers are recreated.

2. After the numpy fix, my first run of the full pipeline stopped after the baseline with:

   ```
   File "/opt/spark/work-dir/main.py", line 97, in task1_pipelines
       stringIndexer = StringIndexer(inputCols=categorical, outputCols=indexOutputCols,
   NameError: name 'indexOutputCols' is not defined
   ```

   I had used `indexOutputCols` before defining it. Fix: define `indexOutputCols` (and the
   one-hot output column names) from `categorical` before creating the stages, then repeat
   the `docker cp` of `main.py` and the `spark-submit`; I had to copy the file again each
   time, since the container keeps the old copy.

3. Harmless warnings in the logs, no action needed: `regParam is zero, which might cause
   numerical instability` (default `LinearRegression` without regularisation) and
   `netlib-blas ... libblas.so.3: cannot open shared object file` (Spark falls back to its
   built-in Java BLAS).