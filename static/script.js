// const video = document.getElementById('camera');
// const canvas = document.getElementById('canvas');
// const resultDiv = document.getElementById('result');
// const ctx = canvas.getContext('2d');

// navigator.mediaDevices.getUserMedia({ video: true })
//   .then(stream => { video.srcObject = stream; })
//   .catch(err => console.error("Camera error:", err));

// document.getElementById('capture').addEventListener('click', async () => {
//   ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
//   const dataUrl = canvas.toDataURL('image/jpeg');

//   const res = await fetch('/predict', {
//     method: 'POST',
//     headers: { 'Content-Type': 'application/json' },
//     body: JSON.stringify({ image: dataUrl })
//   });

//   const result = await res.json();
//   resultDiv.innerHTML = `🎭 Emotion: <strong>${result.emotion}</strong><br>Confidence: ${(result.confidence * 100).toFixed(2)}%`;
// });
const video = document.getElementById('camera');
const canvas = document.getElementById('canvas');
const resultBox = document.getElementById('result');
const emotionLabel = document.getElementById('emotion-label');
const confidenceLabel = document.getElementById('confidence');
const ctx = canvas.getContext('2d');

// Start the webcam
navigator.mediaDevices.getUserMedia({ video: true })
  .then(stream => { video.srcObject = stream; })
  .catch(err => alert("Camera access denied: " + err));

// On capture button click
document.getElementById('capture').addEventListener('click', async () => {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const dataUrl = canvas.toDataURL('image/jpeg');

  resultBox.classList.remove('hidden');
  emotionLabel.textContent = "Detecting...";
  confidenceLabel.textContent = "--";

  const res = await fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: dataUrl })
  });

  const result = await res.json();

  emotionLabel.textContent = result.emotion;
  confidenceLabel.textContent = (result.confidence * 100).toFixed(2) + "%";
});
