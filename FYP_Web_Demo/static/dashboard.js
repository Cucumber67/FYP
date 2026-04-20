// Store the chart objects globally so we can update them without flickering
let fpsChart, spatialChart, ttcChart, confidenceChart;

async function fetchAndUpdate() {
    try {
        const response = await fetch('/api/dashboard_data');
        const data = await response.json();

        // 1. Update FPS Chart
        if (fpsChart) {
            fpsChart.data.datasets[0].data = data.fps;
            fpsChart.update('none'); // 'none' prevents the animation from restarting every second
        } else {
            fpsChart = new Chart(document.getElementById('fpsChart'), {
                type: 'line',
                data: { labels: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'], datasets: [{ label: 'System FPS', data: data.fps, borderColor: 'rgb(75, 192, 192)', tension: 0.3 }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { title: { display: true, text: 'Real-Time Hardware Performance' } } }
            });
        }

        // 2. Update Spatial Chart
        if (spatialChart) {
            spatialChart.data.datasets[0].data = data.spatial;
            spatialChart.update();
        } else {
            spatialChart = new Chart(document.getElementById('spatialChart'), {
                type: 'doughnut',
                data: { labels: ['Center Path', 'Left Cut-in', 'Right Cut-in'], datasets: [{ data: data.spatial, backgroundColor: ['rgb(54, 162, 235)', 'rgb(255, 99, 132)', 'rgb(255, 205, 86)'] }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { title: { display: true, text: 'Hazard Spatial Distribution (Frames in Zone)' } } }
            });
        }

        // 3. Update TTC Chart
        if (ttcChart) {
            ttcChart.data.datasets[0].data = data.ttc;
            ttcChart.update('none');
        } else {
            ttcChart = new Chart(document.getElementById('ttcChart'), {
                type: 'line',
                data: { labels: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'], datasets: [{ label: 'TTC (Seconds)', data: data.ttc, borderColor: 'rgb(255, 99, 132)', backgroundColor: 'rgba(255, 99, 132, 0.2)', fill: true, tension: 0.4 }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { title: { display: true, text: 'Trip Kinematics: Time-to-Collision' } } }
            });
        }

        // 4. Update Confidence Chart
        if (confidenceChart) {
            confidenceChart.data.datasets[0].data = data.confidence;
            confidenceChart.update();
        } else {
            confidenceChart = new Chart(document.getElementById('confidenceChart'), {
                type: 'bar',
                data: { labels: ['Car', 'Bus', 'Motorcycle', 'Truck'], datasets: [{ label: 'Avg Confidence (%)', data: data.confidence, backgroundColor: 'rgba(54, 162, 235, 0.6)' }] },
                options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, max: 100 } }, plugins: { title: { display: true, text: 'AI Model Confidence by Class' } } }
            });
        }
    } catch (error) {
        console.error("Dashboard error:", error);
    }
}

// 1. Draw charts immediately when page loads
window.onload = fetchAndUpdate;

// 2. THE MAGIC LINE: Fetch new data every 1000 milliseconds (1 second) forever!
setInterval(fetchAndUpdate, 1000);