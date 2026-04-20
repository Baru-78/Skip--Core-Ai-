// Utility functions for interacting with the YouTube video player

/**
 * Gets the current video element on the page.
 * @returns {HTMLVideoElement | null}
 */
function getVideoElement() {
  return document.querySelector('video');
}

/**
 * Skips the video to a specific timestamp.
 * @param {number} timeInSeconds 
 */
function skipTo(timeInSeconds) {
  const video = getVideoElement();
  if (video) {
    video.currentTime = timeInSeconds;
  }
}

// Ensure functions are available globally for content.js
window.youtubeHelpers = {
  getVideoElement,
  skipTo
};