# Baseline speaking script

### Baselines
7:00–7:10

So, before we add personal taste, let's see how far simple models can get.

### Two questions before personal taste
7:10–7:35

We start with two questions. First: if we only know the user's usual rating, how well can we do? Second: if we only know the ingredients, how well can we do?

So we built six baselines, in three pairs: constants, user-only, and ingredient-only. All six use the same splits you just saw. And every setting is tuned on validation only.

### The constant trap: one model, two verdicts
7:35–8:15

Let's start with the constants.

The global mean predicts 4.67 for everyone. Always-5 predicts five for everyone. On MAE, always-5 wins. But on MSE, it's the worst model we have. Same predictions, opposite verdicts.

Why? The mean is the best guess for squared error. The median is the best guess for absolute error. And about 76 percent of ratings are five stars, so the median is five.

That's why we pick models by MSE. A model that never goes below five misses every dish that someone actually dislikes. But we still report MAE everywhere.

### User habit: a regularized user bias
8:15–9:05

Our first real baseline uses only the user's habit.

Remember the bias model from class: alpha plus beta-u plus beta-i. A new recipe has no ratings yet, so we can't estimate beta-i. That leaves alpha plus beta-u.

With L2 regularization, the answer is the formula at the top. Take the user's ratings, add k copies of the global mean, and average. So k plays the same role as lambda.

The left plot shows validation MSE as k grows. With no shrinkage, users with one or two ratings get extreme predictions. MSE is 0.352. At k equals five, it drops to 0.330.

The right plot is the median version, for MAE. We add two fake ratings of five, and then take the user's median.

### Ingredients alone: TF-IDF + Ridge
9:05–9:50

The next family ignores the user and only looks at the recipe.

We treat each ingredient list like a document, and turn it into a TF-IDF vector. The vocabulary comes from training recipes only. Then Ridge fits the stars. That's the formula at the top: squared error, plus an L2 penalty alpha on the weights.

We tried thirty settings. Single words beat whole ingredient names, and alpha equals 300 is best.

But look at the y-axis. All thirty settings are within 0.003 of each other. So tuning isn't the problem. The signal is just weak.

### What the ingredient weights say
9:50–10:05

The weights are easy to read. Butter and bacon go with higher ratings. Tofu, applesauce and "substitute" go with lower ones. But most weights are close to zero. And they only tell us which ingredients show up in higher- or lower-rated recipes, not what causes the rating.

### Tuning Ridge for MAE just recreates "always 5"
10:05–10:30

Then, to tune Ridge for MAE instead, we add the same constant to every prediction, and pick the one with the lowest validation MAE. The best one is plus 0.65. And that pushes every single prediction to five. So the tuned model is just always-5 again.

### Code: the baselines
10:30–11:05

Here's the code behind these models.

The user mean is just a few lines. We count how many one- to five-star ratings each user gave. Then the shrunk mean for every user is one matrix product. So trying the whole k grid is instant.

For Ridge, the key line is the TF-IDF fit. It only sees unique training recipes. So validation and test recipes never leak into the vocabulary. We use a sparse solver, so all thirty fits take about two minutes.

### Code: evaluation protocol
11:05–11:35

And this is how we evaluate. In the validation stage, we fit on train, and score the cold-start rows of validation. Every setting is picked here.

In the test stage, it's the same code. We refit on train plus validation, with the settings frozen. We save the test predictions first, and only then read the labels.

For the intervals, we resample users, not reviews, because one user's reviews are related.

### Test results (11,668 first-day reviews)
11:35–12:15

Now the test results, on 11,668 first-day reviews.

Start with MSE, our main metric. The user mean is clearly best, at 0.354. That's 0.049 below the global mean. Ingredient Ridge gets 0.396. That's only 0.006 below the global mean.

On MAE, the order flips. The user median is best, at 0.294, and always-5 is right behind.

Validation gave the same ranking on both metrics. So this isn't just a lucky test set.

### Discussion: what the baselines can and cannot do
12:15–13:00

So what can these baselines do, and what can't they?

The constants cost nothing, but they ignore everything.

The user models are cheap. They give the strongest signal, and k handles users with short histories. But they give the same score to every new recipe. A user who loves desserts and dislikes salads gets the same prediction for both.

Ridge is fast and easy to read, and it works for any recipe. But the signal is weak, and it doesn't know who is rating.

So the bar to beat is a test MSE of 0.354. We will then show whether matching a user's taste to the ingredients can beat it.
