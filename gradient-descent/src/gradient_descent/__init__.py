def main() -> None:
    # This gradient descent python file takes heavy influence from courseras intro to machine learning course with Andrew Ng
    import numpy as np
    import math
    x_train = np.array([1.0, 2.0])
    y_train = np.array([300.0, 500.0])


    def compute_cost(x, y, w, b):  #Tells you how wrong a line is

        # x = inputs, y = actual praices, w = slope, b = intercept.
        n = len(x)
        # n = length of the array
        cost = 0

        for i in range(n):
            f_wb = w*x[i]+b #y=mx+b, soo prediction for a house
            cost = cost + (f_wb - y[i])**2 #cost + error
        total_cost = 1/(2*n)*cost #averages the cost.
        return total_cost

    # compute_gradient function to repeat w - alpha and then the derivative or whatever.

    def compute_gradient(x,y,w,b):
        # Tells the computer which way to change w and b to make it less wrong.
        n = x.shape[0] # number of training examples
        dj_dw = 0
        dj_db = 0 #accumulator variables

        for i in range(n):
            f_wb = w*x[i]+b #prediction based on training data ith index

            dj_dw_i = (f_wb - y[i]) * x[i] #error x input
            dj_db_i = f_wb - y[i] #Just the error

            dj_db += dj_db_i #adding them to accumulator variables
            dj_dw += dj_dw_i

        dj_dw = dj_dw / n
        dj_db = dj_db / n

        return dj_dw, dj_db #returns a tuple.

    # Putting it all together and doing gradient descent

    def gradient_descent(x,y, w_in, b_in, alpha, num_iterations, cost_function, gradient_function):
        #Performs gradient descent to fit w,b, and updates them by taking the number of iterations gradient steps with learning rate alpha
        
        #Arrays to store cost J and w's at each iteration
        J_history = []
        p_history = []
        b = b_in
        w = w_in

        for i in range(num_iterations):
            #calculate gradient and update parameters using gradient_function()
            dj_dw , dj_db = gradient_function(x,y,w,b)

            # Update parameters using equation above
            b = b - alpha * dj_db
            w = w - alpha * dj_dw
            # Save cost J at each iteration

            J_history.append(cost_function(x,y,w,b))
            p_history.append([w,b])
            #Print cost at every interval 10 times
            if i% math.ceil(num_iterations/10) == 0:
                print(f"Iteration {i:4}: Cost {J_history[-1]:0.2e} ",
                  f"dj_dw: {dj_dw: 0.3e}, dj_db: {dj_db: 0.3e}  ",
                  f"w: {w: 0.3e}, b:{b: 0.5e}")

        return w, b, J_history, p_history

    # Actually calling the function

    w_init = 0
    b_init = 0
    iterations = 10000
    tmp_alpha = 0.01

    # Run the function
    w_final, b_final, j_hist, p_hist = gradient_descent(x_train, y_train, w_init, b_init, tmp_alpha, iterations, compute_cost, compute_gradient)

    print(f"(w,b) found by gradient descent: ({w_final},{b_final})")