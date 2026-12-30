transactions = [500, 1200, 45000, 800, 90000, 2000]
fraud = []
for i in transactions:
    if i >10000:
        fraud.append(i)
        
print(fraud)