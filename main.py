from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Load and preprocess the dataset
df = pd.read_csv(r"D:\traun_s_project\Salary_Data.csv")
df = df.dropna()

le_gender = LabelEncoder()
le_education = LabelEncoder()
le_job = LabelEncoder()

df['Gender'] = le_gender.fit_transform(df['Gender'])
df['Education Level'] = le_education.fit_transform(df['Education Level'])
df['Job Title'] = le_job.fit_transform(df['Job Title'])

X = df[['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

def predict_salary(age, gender, education, job_title, experience):
    gender_encoded = le_gender.transform([gender])[0]
    education_encoded = le_education.transform([education])[0]
    job_encoded = le_job.transform([job_title])[0]

    input_data = pd.DataFrame([[age, gender_encoded, education_encoded, job_encoded, experience]],
                              columns=['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience'])

    predicted_salary = model.predict(input_data)[0]
    return round(predicted_salary, 2)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = request.form['age']
        gender = request.form['gender']
        education = request.form['education']
        job_title = request.form['job_title']
        experience = request.form['experience']

        # Check for missing inputs
        if not age or not gender or not education or not job_title or not experience:
            return render_template('index.html', error="Please fill out all fields.")

        age = int(age)
        experience = int(experience)

        # Calculate experience based on age
        if age == 21:
            expected_experience = 0  # No experience if age is 21
        elif age > 21:
            expected_experience = age - 21  # Experience starts after completing education at 21 or 22
        else:
            expected_experience = 0  # No experience for age < 21 (you can change this as needed)

        # Check if the input experience matches the expected experience based on the age
        if experience != expected_experience:
            return render_template('index.html', error="The experience entered does not match your age. Please check your input.")

        # Show "Result not found" if age is less than 20
        if age < 20:
            return render_template('result.html', salary=None, message="Result not found")

        predicted_salary = predict_salary(age, gender, education, job_title, experience)

        return render_template('result.html', salary=predicted_salary, message=None)

    except ValueError:
        return render_template('index.html', error="Invalid input. Please check your entries.")

if __name__ == '__main__':
    app.run(debug=True)
