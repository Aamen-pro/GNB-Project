import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.naive_bayes import GaussianNB

np.random.seed(42)

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target
classes = np.unique(y)
class_names = data.target_names
feature_names = data.feature_names

# Task 1: Stratified train/test split
def train_test_split(X, y, test_size=0.2, seed=42):
    np.random.seed(seed)
    classes = np.unique(y)
    train_indices = []
    test_indices = []
    for c in classes:
        indices = np.where(y == c)[0]
        np.random.shuffle(indices)
        n_test = int(len(indices) * test_size)
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)
print('Train shape:', X_train.shape, 'Test shape:', X_test.shape)
print('\nTrain class counts:')
for c in classes:
    print('Class', c, class_names[c], ':', np.sum(y_train == c))
print('\nTest class counts:')
for c in classes:
    print('Class', c, class_names[c], ':', np.sum(y_test == c))

# Standardization (fit using training data only)
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
std[std == 0] = 1
X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std
X_scaled = (X - mean) / std
print('\nStandardization completed')

# Task 2: Gaussian Naive Bayes implemented from scratch
class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        number_of_samples = len(y)
        number_of_features = X.shape[1]
        number_of_classes = len(self.classes_)
        self.mean_per_class = np.zeros((number_of_classes, number_of_features))
        self.variance_per_class = np.zeros((number_of_classes, number_of_features))
        self.prior_per_class = np.zeros(number_of_classes)
        largest_feature_variance = np.var(X, axis=0).max()
        epsilon = self.var_smoothing * largest_feature_variance
        for class_index, class_label in enumerate(self.classes_):
            X_class = X[y == class_label]
            self.mean_per_class[class_index] = X_class.mean(axis=0)
            self.variance_per_class[class_index] = X_class.var(axis=0) + epsilon
            self.prior_per_class[class_index] = len(X_class) / number_of_samples
        return self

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
            total_log_probability = gaussian_log_likelihood + np.log(class_prior)
            class_scores.append(total_log_probability)
        return np.array(class_scores).T

    def predict(self, X):
        class_scores = self._joint_log_likelihood(X)
        best_class_index = np.argmax(class_scores, axis=1)
        return self.classes_[best_class_index]

    def predict_proba(self, X):
        class_scores = self._joint_log_likelihood(X)
        class_scores -= np.max(class_scores, axis=1, keepdims=True)
        class_probabilities = np.exp(class_scores)
        total_probability = np.sum(class_probabilities, axis=1, keepdims=True)
        class_probabilities /= total_probability
        return class_probabilities

# Hand-computed sanity test: two classes, one feature
print('\nTask 2 sanity test:')
X_tiny = np.array([[1.0], [2.0], [3.0], [7.0], [8.0], [9.0]])
y_tiny = np.array([0, 0, 0, 1, 1, 1])
tiny_model = GaussianNaiveBayes(var_smoothing=0).fit(X_tiny, y_tiny)
print('Class 0 mean (expected 2):', tiny_model.mean_per_class[0, 0])
print('Class 0 variance (population, expected 2/3):', tiny_model.variance_per_class[0, 0])
print('Class 1 mean (expected 8):', tiny_model.mean_per_class[1, 0])
print('Class 1 variance (population, expected 2/3):', tiny_model.variance_per_class[1, 0])
# Example posterior for x=2: explicitly calculate likelihood and prior, normalize
x_one = np.array([[2.0]])
posterior = tiny_model.predict_proba(x_one)[0]
print('Posterior probabilities for x=2:', posterior)
print('For class 0: prior=0.5, Gaussian density at x=2 using mean=2 and variance=2/3;')
print('posterior is normalized across the two class likelihoods.')

# Train scaled and unscaled models for the feature scaling comparison
model_scaled = GaussianNaiveBayes().fit(X_train_scaled, y_train)
y_pred_scaled = model_scaled.predict(X_test_scaled)
model_unscaled = GaussianNaiveBayes().fit(X_train, y_train)
y_pred_unscaled = model_unscaled.predict(X_test)
print('\nTask 1: scaling comparison')
print('Accuracy without standardization:', np.mean(y_pred_unscaled == y_test))
print('Accuracy with standardization:', np.mean(y_pred_scaled == y_test))
print('GNB is not generally dependent on feature scaling because each feature has its own mean and variance;')
print('scaling can nevertheless affect numerical behavior and smoothing, so the measured results may differ.')

# Task 3: metrics written from scratch
def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

def confusion_matrix(y_true, y_pred, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for actual_index in range(len(y_true)):
        actual_class_index = np.where(classes == y_true[actual_index])[0][0]
        predicted_class_index = np.where(classes == y_pred[actual_index])[0][0]
        matrix[actual_class_index, predicted_class_index] += 1
    return matrix

def precision_recall_f1(y_true, y_pred, classes):
    matrix = confusion_matrix(y_true, y_pred, classes)
    number_of_classes = len(classes)
    true_positive = np.zeros(number_of_classes, dtype=int)
    false_positive = np.zeros(number_of_classes, dtype=int)
    false_negative = np.zeros(number_of_classes, dtype=int)
    for class_index in range(number_of_classes):
        true_positive[class_index] = matrix[class_index, class_index]
        false_positive[class_index] = np.sum(matrix[:, class_index]) - true_positive[class_index]
        false_negative[class_index] = np.sum(matrix[class_index, :]) - true_positive[class_index]
    precision = np.zeros(number_of_classes)
    recall = np.zeros(number_of_classes)
    f1 = np.zeros(number_of_classes)
    for class_index in range(number_of_classes):
        if true_positive[class_index] + false_positive[class_index] != 0:
            precision[class_index] = true_positive[class_index] / (true_positive[class_index] + false_positive[class_index])
        if true_positive[class_index] + false_negative[class_index] != 0:
            recall[class_index] = true_positive[class_index] / (true_positive[class_index] + false_negative[class_index])
        if precision[class_index] + recall[class_index] != 0:
            f1[class_index] = 2 * precision[class_index] * recall[class_index] / (precision[class_index] + recall[class_index])
    macro_values = (np.mean(precision), np.mean(recall), np.mean(f1))
    return precision, recall, f1, macro_values

def report_metrics(X_test, y_test, y_pred, classes, title):
    matrix = confusion_matrix(y_test, y_pred, classes)
    precision, recall, f1, macro_values = precision_recall_f1(y_test, y_pred, classes)
    print('\n', title)
    print('Accuracy:', accuracy(y_test, y_pred))
    print('Confusion matrix (rows=true, columns=predicted):\n', matrix)
    print('Precision per class:', precision)
    print('Recall per class:', recall)
    print('F1 per class:', f1)
    print('Macro precision, recall, F1:', macro_values)
    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation='nearest')
    plt.title(title + ' - Confusion Matrix')
    plt.colorbar()
    plt.xticks(np.arange(len(classes)), class_names, rotation=30, ha='right')
    plt.yticks(np.arange(len(classes)), class_names)
    plt.xlabel('Predicted class')
    plt.ylabel('True class')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, matrix[i, j], ha='center', va='center')
    plt.tight_layout()
    plt.show()

report_metrics(X_test_scaled, y_test, y_pred_scaled, classes, 'Scratch GNB - Breast Cancer (scaled)')

# Task 4: Duplicate a strongly informative feature (feature 0: mean radius)
print('\nTask 4: feature duplication experiment (mean radius)')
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
    experiment_accuracy.append(accuracy(y_test, predictions))
    experiment_confidence.append(np.mean(np.max(probabilities, axis=1)))
    print('Copies:', copies, 'Accuracy:', experiment_accuracy[-1], 'Average max probability:', experiment_confidence[-1])
plt.figure(figsize=(8, 5))
plt.plot(copy_counts, experiment_accuracy, marker='o', label='Accuracy')
plt.plot(copy_counts, experiment_confidence, marker='s', label='Average maximum predicted probability')
plt.xlabel('Number of copies of the feature')
plt.ylabel('Score')
plt.title('Effect of duplicating mean-radius feature')
plt.xticks(copy_counts)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
print('Duplicating the same feature makes the naive model count essentially the same evidence repeatedly;')
print('confidence can become inflated even though the duplicated information is not independent.')

# Task 5: Gaussian curves for every feature (one figure per feature)
print('\nTask 5(a): fitted Gaussian curves for each feature')
for feature_index, feature_name in enumerate(feature_names):
    plt.figure(figsize=(7, 5))
    for class_index, class_label in enumerate(classes):
        values = X_train[:, feature_index][y_train == class_label]
        fitted_mean = model_unscaled.mean_per_class[class_index, feature_index]
        fitted_variance = model_unscaled.variance_per_class[class_index, feature_index]
        fitted_std = np.sqrt(fitted_variance)
        x_axis = np.linspace(values.min(), values.max(), 250)
        gaussian_curve = (1 / np.sqrt(2 * np.pi * fitted_variance)) * np.exp(-((x_axis - fitted_mean) ** 2) / (2 * fitted_variance))
        plt.plot(x_axis, gaussian_curve, label=class_names[class_label] + ' Gaussian')
        plt.scatter(values, np.zeros_like(values), s=12, alpha=0.25, label=class_names[class_label] + ' training points' if feature_index == 0 else None)
    plt.title('Fitted Gaussian distributions: ' + feature_name)
    plt.xlabel(feature_name)
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.show()

# Task 5(b): decision regions using a 2-feature visualization.
# The original model is 30-dimensional; for a readable 2D plot, fit a visualization-only model on two features.
feature_pair = [0, 1]  # mean radius and mean texture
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
    plt.scatter(X_test_2d[condition, 0], X_test_2d[condition, 1], label=class_names[class_label], edgecolor='black', s=35)
plt.title('GNB decision regions (2-feature visualization)')
plt.xlabel(feature_names[feature_pair[0]] + ' (standardized)')
plt.ylabel(feature_names[feature_pair[1]] + ' (standardized)')
plt.legend()
plt.tight_layout()
plt.show()
print('Decision boundaries can be curved because the class-specific feature variances differ, producing quadratic terms.')
print('This visualization uses only two features for plotting; the main classifier uses all 30 features.')

# Task 6: Compare with sklearn GaussianNB on the same scaled training data
print('\nTask 6: sklearn comparison')
sklearn_model = GaussianNB(var_smoothing=1e-9).fit(X_train_scaled, y_train)
print('Our means match sklearn theta_:', np.allclose(model_scaled.mean_per_class, sklearn_model.theta_))
print('Our variances match sklearn var_:', np.allclose(model_scaled.variance_per_class, sklearn_model.var_))
print('Our priors match sklearn class_prior_:', np.allclose(model_scaled.prior_per_class, sklearn_model.class_prior_))
print('Our probabilities match sklearn predict_proba:', np.allclose(model_scaled.predict_proba(X_test_scaled), sklearn_model.predict_proba(X_test_scaled)))
sklearn_predictions = sklearn_model.predict(X_test_scaled)
agreement = np.mean(y_pred_scaled == sklearn_predictions) * 100
print('Prediction agreement:', agreement, '%')

# Task 7: Short questions (report answers)
print('\nTask 7: Short answers')
answers = [
    ('Why is it called naive?', 'It is called naive because it assumes that features are conditionally independent given the class. This is often unrealistic, for example tumor measurements such as radius and perimeter are related. Despite this, the classifier can still perform well.'),
    ('Why can P(x) be ignored?', 'P(x) is the same evidence denominator for every candidate class for a fixed sample. Therefore, maximizing P(c|x) is equivalent to maximizing P(x|c)P(c), without calculating P(x).'),
    ('Zero variance without smoothing?', 'A zero variance makes the Gaussian density formula divide by zero and its logarithm undefined. Variance smoothing adds a small positive value to stabilize the calculation.'),
    ('GNB and QDA?', 'Both use Gaussian class-conditional distributions and can produce quadratic decision boundaries. QDA estimates a full covariance matrix for each class, whereas GNB assumes the features are conditionally independent and uses diagonal covariance matrices.'),
    ('Time complexity?', 'Training is O(nd) to compute feature statistics, with class-wise operations yielding O(nd) overall for fixed or accounted class grouping. Predicting one sample costs O(kd), evaluating d features for each of k classes.'),
]
for question, answer in answers:
    print('\n' + question + '\n' + answer)
