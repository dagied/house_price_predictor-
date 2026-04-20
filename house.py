import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv('houses.csv')

# print("================ Some CleanUp =============")
df_new = df.dropna()
df_new = df_new.drop_duplicates() 

x = df_new[['size','bedrooms','bathrooms','kitchen','parking']]
y  = df_new['price']

#here is createing the ml model
model = LinearRegression()
#now we will train our model
model.fit(x,y)

# new_home = pd.DataFrame([
#                           [3000,4,3,1,2],
#                           [2000,3,2,1,1],
#                           [4000,5,4,1,3],
#                           [1500,2,1,1,1]
#                         ],columns=['size','bedrooms','bathrooms','kitchen','parking'])

print("================ Enter your preferences =============")

size =  int(input("Enter the size you want : "))
bedrooms =  int(input("Enter the number of bedroom you want : "))
bathrooms =  int(input("Enter the number of bathroom you want : "))
kitchen =  int(input("Enter the number of kitchen you want : "))
parking =  int(input("Enter the number of parking you want : "))

new_home = pd.DataFrame([[size,bedrooms,bathrooms,kitchen,parking]], columns=['size','bedrooms','bathrooms','kitchen','parking'])


pred = model.predict(new_home)
print("\nthe price of this house will be : ",round(pred[0],2))

# for i in range(len(new_home)):
#     print(new_home.iloc[i].values, "➡️ ", round(pred[i], 2))

# new_home['predicted price'] = pred
# new_home['predicted price'] = new_home['predicted price'].round(2)
# print(new_home)






# print(df.to_string())