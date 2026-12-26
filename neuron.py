x1, x2, x3 = 1.0, 0.5, 0.0      # inputs
w1, w2, w3 = 0.2, 0.8, -0.5     # weights
bias = 0.1

print("x1 * w1 =", x1 * w1)
print("x2 * w2 =", x2 * w2)
print("x3 * w3 =", x3 * w3)

output = x1 * w1 + x2 * w2 + x3 * w3 + bias
print("Output:", output)