import numpy as np
from sklearn.datasets import load_breast_cancer

np.random.seed(42)

# Load dataset
data = load_breast_cancer()
# Features
X = data.data
# Lable
y = data.target

# Train test split
def train_test_split(X, y, test_size=0.2, seed=42):

    np.random.seed(seed)
    # Unique-> بتجيب القيم المختلفه بدون تكرار 
    classes = np.unique(y)
    # impty list
    train_indices = []
    test_indices = []

    for c in classes:

        indices = np.where(y == c)[0]

        np.random.shuffle(indices)

        n_test = int(len(indices) * test_size)

        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    # shuffle-> تلخبط ترتيب اماكن العينات 
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, seed=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# Print class counts
print("\nTrain class counts:")

for c in np.unique(y):
    print("Class", c, ":", np.sum(y_train == c))

print("\nTest class counts:")

for c in np.unique(y):
    print("Class", c, ":", np.sum(y_test == c))


# Standardization
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

std[std == 0] = 1

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

print("\nStandardization completed")

# ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
#                                                                 Task_2

class GaussianNaiveBayes:

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    # Train the model
    def fit(self, X, y):

        self.classes_ = np.unique(y)

        number_of_samples = len(y)
        number_of_features = X.shape[1]
        number_of_classes = len(self.classes_)

        # Store the mean, variance and prior for each class
        self.mean_per_class = np.zeros((number_of_classes, number_of_features))
        self.variance_per_class = np.zeros((number_of_classes, number_of_features))
        self.prior_per_class = np.zeros(number_of_classes)

        # Calculate epsilon
        largest_feature_variance = np.var(X, axis=0).max()
        epsilon = self.var_smoothing * largest_feature_variance

        # Calculate parameters for each class
        for class_index, class_label in enumerate(self.classes_):

            X_class = X[y == class_label]

            self.mean_per_class[class_index] = X_class.mean(axis=0)

            self.variance_per_class[class_index] = X_class.var(axis=0)

            self.variance_per_class[class_index] += epsilon

            self.prior_per_class[class_index] = len(X_class) / number_of_samples

        return self

    # Calculate log probability for each class
    def _joint_log_likelihood(self, X):

        class_scores = []

        for class_index in range(len(self.classes_)):

            class_mean = self.mean_per_class[class_index]
            class_variance = self.variance_per_class[class_index]
            class_prior = self.prior_per_class[class_index]

            gaussian_log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * class_variance)
                + ((X - class_mean) ** 2) / class_variance,
                axis=1
            )

            log_prior = np.log(class_prior)

            total_log_probability = gaussian_log_likelihood + log_prior

            class_scores.append(total_log_probability)

        return np.array(class_scores).T

    # Predict the class
    def predict(self, X):

        class_scores = self._joint_log_likelihood(X)

        best_class_index = np.argmax(class_scores, axis=1)

        predicted_class = self.classes_[best_class_index]

        return predicted_class

    # Calculate probabilities
    def predict_proba(self, X):

        class_scores = self._joint_log_likelihood(X)

        class_scores -= np.max(class_scores, axis=1, keepdims=True)

        class_probabilities = np.exp(class_scores)

        total_probability = np.sum(
            class_probabilities,
            axis=1,
            keepdims=True
        )

        class_probabilities /= total_probability

        return class_probabilities



model = GaussianNaiveBayes()

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("Predicted labels:", y_pred[:10])
print("Actual labels:", y_test[:10])
print("="*75)
print("Classes:", model.classes_)

print("Mean for each class:")
print(model.mean_per_class)

print("Variance for each class:")
print(model.variance_per_class)

print("Prior for each class:")
print(model.prior_per_class)
# ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
#                                                                 Task_3

# Confusion Matrix

number_of_classes = len(model.classes_)

confusion_matrix = np.zeros(
    (number_of_classes, number_of_classes),
    dtype=int
)

for actual_index in range(len(y_test)):

    actual_class = y_test[actual_index]
    predicted_class = y_pred[actual_index]

    actual_class_index = np.where(
        model.classes_ == actual_class
    )[0][0]

    predicted_class_index = np.where(
        model.classes_ == predicted_class
    )[0][0]

    confusion_matrix[
        actual_class_index,
        predicted_class_index
    ] += 1


print("\nConfusion Matrix:")
print(confusion_matrix)


# Calculate TP, TN, FP, FN

true_positive = np.zeros(number_of_classes, dtype=int)
true_negative = np.zeros(number_of_classes, dtype=int)
false_positive = np.zeros(number_of_classes, dtype=int)
false_negative = np.zeros(number_of_classes, dtype=int)

for class_index in range(number_of_classes):

    true_positive[class_index] = confusion_matrix[
        class_index, class_index
    ]

    false_positive[class_index] = np.sum(
        confusion_matrix[:, class_index]
    ) - true_positive[class_index]

    false_negative[class_index] = np.sum(
        confusion_matrix[class_index, :]
    ) - true_positive[class_index]

    true_negative[class_index] = (
        np.sum(confusion_matrix)
        - true_positive[class_index]
        - false_positive[class_index]
        - false_negative[class_index]
    )


print("\nTP:", true_positive)
print("TN:", true_negative)
print("FP:", false_positive)
print("FN:", false_negative)


# Accuracy

correct_predictions = np.sum(y_test == y_pred)

total_predictions = len(y_test)

accuracy = correct_predictions / total_predictions

print("\nAccuracy:", accuracy)


# Precision, Recall and F1-Score

precision_per_class = np.zeros(number_of_classes)
recall_per_class = np.zeros(number_of_classes)
f1_score_per_class = np.zeros(number_of_classes)

for class_index in range(number_of_classes):

    if true_positive[class_index] + false_positive[class_index] != 0:

        precision_per_class[class_index] = (
            true_positive[class_index]
            / (true_positive[class_index] + false_positive[class_index])
        )

    if true_positive[class_index] + false_negative[class_index] != 0:

        recall_per_class[class_index] = (
            true_positive[class_index]
            / (true_positive[class_index] + false_negative[class_index])
        )

    if precision_per_class[class_index] + recall_per_class[class_index] != 0:

        f1_score_per_class[class_index] = (
            2 * precision_per_class[class_index] * recall_per_class[class_index]
            / (precision_per_class[class_index] + recall_per_class[class_index])
        )


print("\nPrecision per class:", precision_per_class)
print("Recall per class:", recall_per_class)
print("F1-Score per class:", f1_score_per_class)


# Macro Average

macro_precision = np.mean(precision_per_class)

macro_recall = np.mean(recall_per_class)

macro_f1_score = np.mean(f1_score_per_class)


print("\nMacro Precision:", macro_precision)
print("Macro Recall:", macro_recall)
print("Macro F1-Score:", macro_f1_score)



import matplotlib.pyplot as plt
classes = np.unique(y)
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB

# Task 3: Display the confusion matrix as a heat-map (the calculations above remain unchanged)
plt.figure(figsize=(6, 5))
plt.imshow(confusion_matrix, interpolation='nearest')
plt.title('Confusion Matrix - Breast Cancer Dataset')
plt.colorbar()
plt.xticks(np.arange(number_of_classes), model.classes_)
plt.yticks(np.arange(number_of_classes), model.classes_)
plt.xlabel('Predicted class')
plt.ylabel('True class')
for i in range(confusion_matrix.shape[0]):
    for j in range(confusion_matrix.shape[1]):
        plt.text(j, i, confusion_matrix[i, j], ha='center', va='center')
plt.tight_layout()
plt.show()

# Task 4: Breaking the naive assumption
# Duplicate one informative feature (mean radius) several times
print('\nTask 4: Feature duplication experiment')
feature_index = 0
copy_counts = [1, 3, 5, 10]
experiment_accuracy = []
experiment_confidence = []

for copies in copy_counts:
    X_train_exp = np.tile(X_train_scaled[:, feature_index:feature_index + 1], (1, copies))
    X_test_exp = np.tile(X_test_scaled[:, feature_index:feature_index + 1], (1, copies))

    experiment_model = GaussianNaiveBayes().fit(X_train_exp, y_train)
    predictions = experiment_model.predict(X_test_exp)
    probabilities = experiment_model.predict_proba(X_test_exp)

    experiment_accuracy.append(np.mean(y_test == predictions))
    experiment_confidence.append(np.mean(np.max(probabilities, axis=1)))

    print('Copies:', copies)
    print('Accuracy:', experiment_accuracy[-1])
    print('Average maximum predicted probability:', experiment_confidence[-1])

plt.figure(figsize=(8, 5))
plt.plot(copy_counts, experiment_accuracy, marker='o', label='Accuracy')
plt.plot(copy_counts, experiment_confidence, marker='s', label='Average maximum predicted probability')
plt.xlabel('Number of feature copies')
plt.ylabel('Score')
plt.title('Effect of duplicating mean radius')
plt.xticks(copy_counts)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print('Duplicating the same feature causes the model to count the same evidence repeatedly.')
print('This can increase confidence without adding new information and may affect accuracy.')

# Task 5(a): Plot the fitted Gaussian curves for every feature
print('\nTask 5(a): Gaussian curves for all features')
model_unscaled = GaussianNaiveBayes().fit(X_train, y_train)
feature_names = data.feature_names
class_names = data.target_names

for feature_index, feature_name in enumerate(feature_names):
    plt.figure(figsize=(7, 5))

    for class_index, class_label in enumerate(model.classes_):
        values = X_train[:, feature_index][y_train == class_label]
        fitted_mean = model_unscaled.mean_per_class[class_index, feature_index]
        fitted_variance = model_unscaled.variance_per_class[class_index, feature_index]
        fitted_std = np.sqrt(fitted_variance)
        x_axis = np.linspace(values.min(), values.max(), 250)
        gaussian_curve = (1 / np.sqrt(2 * np.pi * fitted_variance)) * np.exp(
            -((x_axis - fitted_mean) ** 2) / (2 * fitted_variance)
        )

        plt.plot(x_axis, gaussian_curve, label=class_names[class_label] + ' Gaussian')
        plt.scatter(values, np.zeros_like(values), s=12, alpha=0.25,
                    label=class_names[class_label] + ' training points')

    plt.title('Fitted Gaussian distributions: ' + feature_name)
    plt.xlabel(feature_name)
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.show()

# Task 5(b): Decision regions with a two-feature visualization
# The original classifier uses all features; only this visualization uses two features.
feature_pair = [0, 1]
X_train_2d = X_train_scaled[:, feature_pair]
X_test_2d = X_test_scaled[:, feature_pair]
model_2d = GaussianNaiveBayes().fit(X_train_2d, y_train)

margin = 0.75
x_min, x_max = X_train_2d[:, 0].min() - margin, X_train_2d[:, 0].max() + margin
y_min, y_max = X_train_2d[:, 1].min() - margin, X_train_2d[:, 1].max() + margin
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
mesh = np.c_[xx.ravel(), yy.ravel()]
Z = model_2d.predict(mesh).reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, alpha=0.3)
for class_label in classes:
    condition = y_test == class_label
    plt.scatter(X_test_2d[condition, 0], X_test_2d[condition, 1],
                label=class_names[class_label], edgecolor='black', s=35)
plt.title('GNB decision regions (two-feature visualization)')
plt.xlabel(feature_names[feature_pair[0]] + ' (standardized)')
plt.ylabel(feature_names[feature_pair[1]] + ' (standardized)')
plt.legend()
plt.tight_layout()
plt.show()

print('Decision boundaries can be curved because the class-specific variances differ,')
print('which creates quadratic terms in the decision function.')

# Task 6: Compare with scikit-learn GaussianNB
print('\nTask 6: Comparison with sklearn')
sklearn_model = SklearnGaussianNB(var_smoothing=1e-9).fit(X_train_scaled, y_train)

print('Our means match sklearn theta_:', np.allclose(model.mean_per_class, sklearn_model.theta_))
print('Our variances match sklearn var_:', np.allclose(model.variance_per_class, sklearn_model.var_))
print('Our priors match sklearn class_prior_:', np.allclose(model.prior_per_class, sklearn_model.class_prior_))
print('Our predict_proba matches sklearn:', np.allclose(model.predict_proba(X_test_scaled), sklearn_model.predict_proba(X_test_scaled)))

sklearn_predictions = sklearn_model.predict(X_test_scaled)
agreement = np.mean(y_pred == sklearn_predictions) * 100
print('Prediction agreement:', agreement, '%')

# Task 7: Short questions
print('\nTask 7: Short questions')
answers = [
    ('Why is the classifier called naive?',
     'It is called naive because it assumes that features are conditionally independent given the class. This assumption can be false, for example tumor radius and perimeter are related measurements. Even when the assumption is not fully true, the classifier can still perform well.'),
    ('Why can P(x) be ignored?',
     'For a given sample, P(x) is the same for every candidate class. Therefore, maximizing the posterior is equivalent to maximizing P(x|c)P(c), without computing the common denominator.'),
    ('What happens with zero variance without smoothing?',
     'The Gaussian formula divides by the variance, and its logarithm also becomes undefined when the variance is zero. Adding variance smoothing provides a small positive value and avoids this problem.'),
    ('How is GNB related to QDA?',
     'Both classifiers model class-conditional feature distributions using Gaussian distributions and can produce quadratic decision boundaries. QDA estimates a full covariance matrix per class, while GNB assumes conditional independence and uses diagonal covariance matrices.'),
    ('What is the time complexity?',
     'Training takes O(nd) to compute the class-wise feature statistics (with the class grouping included in the overall data pass). Predicting one sample takes O(kd), since d features are evaluated for each of k classes.'),
]

for question, answer in answers:
    print('\n' + question)
    print(answer)
