import matplotlib.pyplot as plt
import numpy as np
# "C:\Users\gauta\AppData\Local\Programs\Python\Python39\python.exe" 
# "c:\Users\gauta\OneDrive\machine learning full\machine learning\linear regression.py"

x_train=np.array([1.0,2.0])
y_train=np.array([3.0,4.0])
print(f"x_train={x_train}")
print(f"y_train={y_train}")



print(f"x.train.shape:{x_train.shape}")
m=x_train.shape[0]
print(f"number of training examples is:{m}")

i=0
x_i=x_train.shape[i]
y_i=y_train.shape[i]
print (f"(x^({i}), y^({i}))=({x_i},{y_i})")


plt.scatter(x_train,y_train,marker='x',c='r')
plt.title("housing prices")
plt.ylabel('price(in 1000 of dollars)')
plt.xlabel('size(in 1000 sqt)')
plt.show()


w=100
b=100
print(f"w:{w}")
print(f"b:{b}")

def compute_module_output(x,w,b):
    m=x.shape[0]
#     np.zero(n) will return a one-dimensional numpy array with  𝑛
#   entries
    f_wb=np.zeros(m)
    for i in range(m):
        f_wb[i]=w*x[i]+b
        return f_wb
    
temp_f_wb = "compute_model_output"(x_train,w,b)
# Plot our model prediction
plt.plot(x_train,temp_f_wb,c=b,label= 'our prediction')
plt.scatter(x_train,y_train,marker='x',c='r',label='actual values')
plt.title("housing prices")
plt.ylabel('price(in 1000 of dollars)')
plt.xlabel('size(in 1000 sqt)')
plt.legend()
plt.show()

w=100
b=100
x_i=1.2
cost_1200sqft=w*x_i+b
print(f"$ {cost_1200sqft:.0f } thousand dollars")
