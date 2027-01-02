(() => {
  const views = ['analysis', 'progress', 'motion', 'sim'];
  function navigate() {
    const target = views.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'analysis';
    for (const view of views) {
      document.getElementById(view).hidden = view !== target;
      const link = $('nav a[href="#' + view + '"]');
      if (view === target) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    if (target !== 'analysis') {
      $('#camera').open = false;
      $('#annotatedVideo').pause();
      $('#localPreview').pause();
    }
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', navigate);
  navigate();
  $('#camera').ontoggle = () => {
    if (!$('#camera').open) $('#cameraStop').click();
  };
  $('#again').onclick = () => {
    $('#annotatedVideo').pause();
    $('#analysis').scrollIntoView();
    $('#video').focus({preventScroll:true});
  };
  const tip = $('#tip').textContent;
  const angle = $('[name=camera_view]').parentElement;
  function updateMode() {
    const solo = form.elements.pose_only.value === 'true';
    $('#angle').hidden = !solo;
    (solo ? $('#angle') : $('#matchAngle')).prepend(angle);
    $('#tip').textContent = solo ? 'Use a fixed camera and keep the player’s full body visible.' : tip;
    for (const name of ['ball_color','fast_rally','use_learned_model','enable_pose']) {
      form.elements[name].parentElement.hidden = solo;
    }
  }
  form.querySelectorAll('[name=pose_only]').forEach(el => el.onchange = updateMode);
  updateMode();

  const drop = $('.drop'), input = $('#video'), info = $('#fileInfo');
  const formats = info.textContent;
  input.addEventListener('change', () => {
    const file = input.files[0];
    const large = file && file.size > maxUploadBytes;
    input.setCustomValidity(large ? 'Choose a file up to 4 GiB.' : '');
    info.textContent = file ? (file.size / 1048576).toFixed(1) + ' MB' + (large ? ' · Exceeds 4 GiB limit' : '') : formats;
    $('#browse').textContent = file ? 'Change video' : 'Choose video';
    $('#fileName').textContent = file?.name || 'Drop your video here';
    drop.classList.toggle('error', !!large);
    if (!file) {
      resetCalibration();
      local.removeAttribute('src');
      ready = false;
      frameImage = null;
      msg.textContent = 'Choose a video first.';
    }
  });
  $('#localPreview').addEventListener('loadedmetadata', e => {
    const v = e.target;
    if (input.files.length && input.validity.valid && isFinite(v.duration)) {
      info.textContent = (input.files[0].size / 1048576).toFixed(1) + ' MB · ' +
        v.videoWidth + ' × ' + v.videoHeight + ' · ' + Math.floor(v.duration/60) + ' min ' + Math.floor(v.duration%60) + ' s' + (v.duration>3600?' · First 60 min from selected start':'');
    }
  });
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => {
    e.preventDefault();
    drop.classList.remove('over');
    const files = e.dataTransfer.files;
    if (files.length !== 1 || !/\.(mp4|mov|avi|mkv|webm)$/i.test(files[0].name)) {
      info.textContent = 'Drop one video. ' + formats;
      return;
    }
    input.files = files;
    input.dispatchEvent(new Event('change'));
  };
})();
