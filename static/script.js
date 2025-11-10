let metricsInterval = null;
let alarmPlaying = false; // track if alarm is playing
const alarmSound = document.getElementById('alarmSound');

function updateMetrics() {
    fetch('/metrics')
        .then(res => res.json())
        .then(data => {
            const earEl = document.getElementById('ear');
            const blinkEl = document.getElementById('blinks');
            const perclosEl = document.getElementById('perclos');
            const suggestionEl = document.getElementById('suggestion');

            // Update values
            earEl.innerText = data.ear ? data.ear.toFixed(2) : '0.00';
            blinkEl.innerText = data.blink_count;
            perclosEl.innerText = data.perclos;
            suggestionEl.innerText = data.suggestion;

            // Dynamic color changes
            earEl.style.color = data.ear >= 0.25 ? "green" : "red";
            perclosEl.style.color = data.perclos > 40 ? "red" : "green";
            suggestionEl.style.color = data.perclos > 40 ? "red" : "green";
            blinkEl.style.color = "black";

            // Alarm if PERCLOS > 40%
            if (data.perclos > 40) {
                if (!alarmPlaying) {
                    alarmSound.play();
                    alarmPlaying = true;
                }
            } else {
                if (alarmPlaying) {
                    alarmSound.pause();
                    alarmSound.currentTime = 0;
                    alarmPlaying = false;
                }
            }
        });
}

function startMetrics() {
    if (!metricsInterval) {
        metricsInterval = setInterval(updateMetrics, 500);
    }
}

function stopMetrics() {
    if (metricsInterval) {
        clearInterval(metricsInterval);
        metricsInterval = null;
        // Stop alarm when stopping
        alarmSound.pause();
        alarmSound.currentTime = 0;
        alarmPlaying = false;
    }
}

function startCam() {
    fetch('/start').then(() => {
        startMetrics();
    });
}

function stopCam() {
    fetch('/stop').then(() => {
        stopMetrics();
    });
}

// Image upload preview
const uploadInput = document.getElementById('upload');
const uploadedPreview = document.getElementById('uploadedPreview');

uploadInput.addEventListener('change', function() {
    const file = this.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            uploadedPreview.src = e.target.result;
        }
        reader.readAsDataURL(file);
    }
});

/* ---------------------- */
/* ✅ NEW: Prediction Logic */
/* ---------------------- */
function predictImage() {
    const file = uploadInput.files[0];
    if (!file) {
        alert("Please upload an image first!");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    fetch("/predict", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        const resultEl = document.getElementById("predictionResult");
        resultEl.innerText = "Prediction: " + data.prediction;

        // Color highlight
        if (data.prediction.toLowerCase().includes("closed")) {
            resultEl.style.color = "red";
        } else {
            resultEl.style.color = "green";
        }
    })
    .catch(err => {
        console.error("Prediction error:", err);
    });
}
