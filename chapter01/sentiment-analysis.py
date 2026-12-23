from transformers import pipeline

def collect_input():
    customer_inputs = []
    
    while True:
        cust_input = input("Enter customer feedback (Press Enter to stop): ")
        if cust_input:
            customer_inputs.append(cust_input)
        else:
            break

    print("Following inputs were entered")

    for inputs in customer_inputs:
        print(inputs)

    return customer_inputs



def main():
    classifier = pipeline("sentiment-analysis")
    

    collect_inputs = collect_input()
    if collect_inputs:
        results = classifier(collect_inputs)

        for result in results:
            label = result['label']
            score = result['score']
            print(f"The statement is {label} and the positivity score is {score*100}%")

if __name__ == "__main__":
    main()