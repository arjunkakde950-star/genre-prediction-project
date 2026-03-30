import matplotlib.pyplot as plt

models = ['Random Forest', 'Logistic Regression']
accuracy = [0.148, 0.13]  # replace with your actual values

plt.bar(models, accuracy)
plt.title("Model Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()