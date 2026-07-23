document.addEventListener('DOMContentLoaded', async () => {
    try {
        const metrics = await fetchApi('/metrics');
        document.getElementById('stat-accuracy').textContent = `${(metrics.accuracy * 100).toFixed(1)}%`;
        document.getElementById('stat-fpr').textContent = `${(metrics.fpr * 100).toFixed(1)}%`;
    } catch (error) {
        console.warn('Failed to load metrics for homepage stats:', error.message);
    }

    try {
        const info = await fetchApi('/system-info');
        const total = info.modalities.length;
        const active = info.modalities.filter((m) => m.status === 'active').length;
        document.getElementById('stat-modalities').textContent = `${active} / ${total}`;
    } catch (error) {
        console.warn('Failed to load system info for homepage stats:', error.message);
    }
});
