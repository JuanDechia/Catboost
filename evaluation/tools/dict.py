def convert_to_dict(input_string):
    # Remove brackets and split the string into list of strings
    items = input_string.replace('[', '').replace(']', '').split(', ')
    
    # Initialize an empty dictionary
    result_dict = {}
    
    # Iterate over each item in the list
    for item in items:
        # Split each item into key and value
        key, value = item.split(': ')
        
        # Convert the value to float
        value = float(value)
        
        # If the value is a whole number, convert it to an integer
        if value.is_integer():
            value = int(value)
        
        # Add the key-value pair to the dictionary
        result_dict[key] = value
    
    return result_dict

# Test the function
input_string = "[max_depth: 6, learning_rate: 0.04735190439636314, lambda: 0.932728439391391, subsample: 0.9242265357390725, colsample_bytree: 0.6946701488440754, colsample_bynode: 0.11164131886534395, colsample_bylevel: 0.2958415757456343, min_child_weight: 9]"
print(convert_to_dict(input_string))

