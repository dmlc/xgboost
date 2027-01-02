context("Categorical recoding")

n_threads <- 2

test_that("data.frame factors are recoded by level during prediction", {
  train <- data.frame(
    f = factor(c("", "b", "猫", NA), levels = c("", "b", "猫", "unused")),
    num = 0
  )
  # Drop "b" and move "猫" from code 2 to code 0. Only numeric zeros are missing.
  test <- data.frame(f = factor(c("猫", "", NA), levels = c("猫", "")), num = 0)
  params <- list(max_depth = 1, learning_rate = 1, reg_lambda = 0, nthread = n_threads)
  for (make_dm in list(xgb.DMatrix, xgb.QuantileDMatrix)) {
    dtrain <- make_dm(train, label = c(1, 1, 0, 1), missing = 0, nthread = n_threads)
    expect_equal(xgb.get.DMatrix.num.non.missing(dtrain), 3)
    model <- xgb.train(params, dtrain, nrounds = 1)
    model <- xgb.load.raw(xgb.save.raw(model))

    # The single split isolates "猫" from every other value, including NA.
    expected <- c(0, 1, 1)
    expect_equal(unname(predict(model, test, missing = 0)), expected)
    dtest <- xgb.DMatrix(test, missing = 0, nthread = n_threads)
    expect_equal(predict(model, dtest), expected)
    # Quantization must also preserve "猫" when it takes the unused trailing code.
    reordered <- test
    reordered$f <- factor(test$f, levels = c("", "unused", "b", "猫"))
    qtest <- xgb.QuantileDMatrix(reordered, ref = dtrain, missing = 0, nthread = n_threads)
    expect_equal(predict(model, qtest), expected)

    unseen <- data.frame(f = factor("new"), num = 0)
    expect_error(predict(model, unseen), "Found a category not in the training")
  }
})

test_that("reference categories can be reused independently of their source", {
  data <- data.frame(f = factor(c("a", "b")))
  categories <- xgb.get.categories(xgb.DMatrix(data, nthread = n_threads))
  expect_s3_class(categories, "xgb.Categories")
  gc()

  data$f <- factor(data$f, levels = c("b", "a"))
  dm <- xgb.DMatrix(data, feature_types = categories, nthread = n_threads)
  expect_equal(as.numeric(xgb.get.DMatrix.data(dm)[, 1]), c(0, 1))
  numeric_dm <- xgb.DMatrix(data.frame(x = 1:2), nthread = n_threads)
  expect_null(xgb.get.categories(numeric_dm))
})

test_that("training continuation uses the original factor encoding", {
  train <- data.frame(f = factor(c("a", "b", "a", "b"), levels = c("a", "b", "unused")), x = 0)
  y <- c(0, 1, 0, 1)
  params <- list(max_depth = 1, learning_rate = 0.5, reg_lambda = 0, nthread = n_threads)
  dtrain <- xgb.DMatrix(train, label = y, missing = 0, nthread = n_threads)
  model <- xgb.train(params, dtrain, nrounds = 1)
  model <- xgb.load.raw(xgb.save.raw(model))
  full <- xgb.train(params, dtrain, nrounds = 2)
  expected <- predict(full, dtrain)

  check_continuation <- function(dnew) {
    continued <- xgb.train(params, dnew, nrounds = 1, xgb_model = model)
    expect_equal(predict(continued, dtrain), expected)
  }

  # Swap the observed codes and drop the unused level.
  newdata <- data.table::as.data.table(train)
  newdata$f <- factor(train$f, levels = c("b", "a"))
  categories <- xgb.get.categories(model)
  for (reference in list(categories, xgb.get.categories(dtrain))) {
    dnew <- xgb.DMatrix(
      newdata, label = y, feature_types = reference, missing = 0, nthread = n_threads
    )
    expect_equal(getinfo(dnew, "feature_type"), c("c", "float"))
    expect_equal(xgb.get.DMatrix.data(dnew), xgb.get.DMatrix.data(dtrain))
    check_continuation(dnew)
    check_continuation(xgb.QuantileDMatrix(
      newdata, label = y, feature_types = reference, ref = dtrain, missing = 0, nthread = n_threads
    ))
  }

  # Each batch has its own encoding but shares the same reference.
  iterator <- xgb.DataIter(
    f_reset = function(env) env$i <- 0L,
    f_next = function(env) {
      env$i <- env$i + 1L
      if (env$i > 2L) return(NULL)
      batch <- if (env$i == 1L) train[1:2, ] else newdata[3:4, ]
      xgb.DataBatch(batch, label = c(0, 1), feature_types = categories)
    }
  )
  check_continuation(xgb.QuantileDMatrix.from_iterator(iterator, missing = 0, nthread = n_threads))
  check_continuation(xgb.ExtMemDMatrix(
    iterator, cache_prefix = tempfile(), missing = 0, nthread = n_threads
  ))

  unseen <- data.frame(f = factor("new"), x = 0)
  expect_error(xgb.DMatrix(unseen, feature_types = categories), "Found a category not in the training")
})
