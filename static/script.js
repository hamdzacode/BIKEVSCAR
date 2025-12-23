document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewArea = document.getElementById('preview-area');
    const imagePreview = document.getElementById('image-preview');
    const removeBtn = document.getElementById('remove-btn');
    const processing = document.getElementById('processing');
    const resultCard = document.getElementById('result-card');

    // Drag & Drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFile(fileInput.files[0]);
        }
    });

    removeBtn.addEventListener('click', () => {
        resetUI();
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file (JPG, PNG).');
            return;
        }

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropZone.classList.add('hidden');
            previewArea.classList.remove('hidden');
            predictImage(file);
        };
        reader.readAsDataURL(file);
    }

    function resetUI() {
        fileInput.value = '';
        imagePreview.src = '';
        previewArea.classList.add('hidden');
        dropZone.classList.remove('hidden');
        resultCard.classList.add('hidden');
        processing.classList.add('hidden');
    }

    async function predictImage(file) {
        // UI State: Processing
        processing.classList.remove('hidden');
        resultCard.classList.add('hidden');

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.error) throw new Error(data.error);

            displayResult(data);
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to analyze image. Please try again.');
        } finally {
            processing.classList.add('hidden');
        }
    }

    function displayResult(data) {
        // Update Result Text
        const resultText = document.getElementById('result-text');
        resultText.textContent = data.class;

        // Confidence Badge
        const confidenceBadge = document.getElementById('confidence-badge');
        confidenceBadge.textContent = `${(data.confidence * 100).toFixed(1)}%`;

        // Update Progress Bars
        const bikeProb = (data.probabilities.Bike * 100).toFixed(1);
        const carProb = (data.probabilities.Car * 100).toFixed(1);

        document.getElementById('bar-bike').style.width = `${bikeProb}%`;
        document.getElementById('prob-bike').textContent = `${bikeProb}%`;

        document.getElementById('bar-car').style.width = `${carProb}%`;
        document.getElementById('prob-car').textContent = `${carProb}%`;

        // Reveal Result
        resultCard.classList.remove('hidden');
    }
});
