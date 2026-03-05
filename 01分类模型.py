from sklearn.neighbors import KNeighborsClassifier

x_train=[[0],[1],[2],[3]]
y_train=[0,0,1,1]
x_test=[[5]]

model=KNeighborsClassifier(n_neighbors=2)

model.fit(x_train,y_train)

y_pre=model.predict(x_test)

print(y_pre)