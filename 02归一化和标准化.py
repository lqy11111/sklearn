from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler, StandardScaler

x = [[90, 2, 10, 40], [60, 4, 15, 45], [75, 3, 13, 46]]

# process=MinMaxScaler()
#
# data=process.fit_transform(x)
#
# print(data)

process=StandardScaler()

data=process.fit_transform(x)

print(data)
print(process.mean_)