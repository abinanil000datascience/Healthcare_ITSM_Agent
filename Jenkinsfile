pipeline {
    agent any

    environment {
        IMAGE_NAME = "healthcare-itsm-copilot"
        IMAGE_TAG  = "${env.BUILD_NUMBER ?: 'latest'}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Unit & Guardrail Tests') {
            steps {
                sh '''
                    python3 -m venv .venv
                    . .venv/bin/activate
                    pip install --no-cache-dir -r requirements.txt
                    python -m spacy download en_core_web_sm
                    pytest -v
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                sh "docker build -t ${IMAGE_NAME}:${IMAGE_TAG} -t ${IMAGE_NAME}:latest ."
            }
        }
    }

    post {
        always {
            cleanWs()
        }
    }
}