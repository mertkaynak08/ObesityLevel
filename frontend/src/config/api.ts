const rawApiUrl = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export const API_BASE = rawApiUrl.replace(/\/+$/, '');
