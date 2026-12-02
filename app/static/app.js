(function () {

  // =========================================================
  // TOAST
  // =========================================================

  const toast = document.getElementById('toast');

  const showToast = (message) => {

    if (!toast) return;

    toast.textContent = message;
    toast.classList.add('show');

    window.clearTimeout(showToast._timer);

    showToast._timer = window.setTimeout(() => {
      toast.classList.remove('show');
    }, 3800);
  };

  window.showToast = showToast;  // чтобы всплывающие окна работали и на странице администратора


  // =========================================================
  // ЗАГРУЗКА PDF
  // =========================================================

  const uploadForm = document.getElementById('uploadForm');
  const fileInput = document.getElementById('fileInput');
  const chooseFileBtn = document.getElementById('chooseFileBtn');

  const fileTitle = document.getElementById('fileTitle');
  const fileHint = document.getElementById('fileHint');
  const selectedFile = document.getElementById('selectedFile');
  const dropzone = document.getElementById('dropzone');
  const analyzeBtn = document.getElementById('analyzeBtn');


  // ---------------------------------------------------------
  // Открытие проводника
  // ---------------------------------------------------------

  if (chooseFileBtn && fileInput) {

    chooseFileBtn.addEventListener('click', (event) => {

      event.preventDefault();
      event.stopPropagation();

      fileInput.click();

    });

  }


  // ---------------------------------------------------------
  // Отображение выбранного файла
  // ---------------------------------------------------------

  const displayFile = (file) => {

    if (!file) return;


    fileTitle.textContent = 'Файл выбран';

    fileHint.textContent = 'Документ готов к проверке';


    const sizeMb = file.size / 1024 / 1024;

    selectedFile.textContent =
      `${file.name} · ${sizeMb.toFixed(2)} МБ`;


    dropzone.classList.add('has-file');

  };


  if (fileInput) {

    fileInput.addEventListener('change', () => {

      const file = fileInput.files[0];

      displayFile(file);

    });

  }


  // =========================================================
  // DRAG & DROP
  // =========================================================

  if (dropzone) {

    ['dragenter', 'dragover'].forEach((eventName) => {

      dropzone.addEventListener(eventName, (event) => {

        event.preventDefault();
        event.stopPropagation();

        dropzone.classList.add('dragging');

      });

    });


    ['dragleave', 'drop'].forEach((eventName) => {

      dropzone.addEventListener(eventName, (event) => {

        event.preventDefault();
        event.stopPropagation();

        dropzone.classList.remove('dragging');

      });

    });


    dropzone.addEventListener('drop', (event) => {

      const files = event.dataTransfer.files;

      if (!files || !files.length || !fileInput) {
        return;
      }


      const file = files[0];


      // Проверяем формат

      if (
        file.type !== 'application/pdf' &&
        !file.name.toLowerCase().endsWith('.pdf')
      ) {

        showToast('Можно загрузить только PDF-файл.');

        return;
      }


      try {

        fileInput.files = files;

        displayFile(file);

      } catch (error) {

        showToast('Не удалось выбрать файл.');

      }

    });

  }


  // =========================================================
  // ПРОВЕРКА ДОКУМЕНТА
  // =========================================================

  if (uploadForm) {

    uploadForm.addEventListener('submit', async (event) => {

      event.preventDefault();


      if (!fileInput || !fileInput.files.length) {

        showToast('Сначала выберите PDF-файл.');

        return;

      }


      const file = fileInput.files[0];


      if (
        file.type !== 'application/pdf' &&
        !file.name.toLowerCase().endsWith('.pdf')
      ) {

        showToast('Можно загрузить только PDF-файл.');

        return;

      }


      if (analyzeBtn) {

        analyzeBtn.disabled = true;
        analyzeBtn.textContent = 'Проверка документа…';

      }


      try {

        const response = await fetch(uploadForm.action || '/analyze', {
          method: 'POST',
          body: new FormData(uploadForm),
        });


        // успех: сервер перенаправил на страницу отчёта (или на страницу входа, если сессия истекла)
        if (response.redirected) {

          window.location.href = response.url;

          return;

        }


        let message = 'Не удалось проверить документ. Повторите попытку.';

        try {

          const data = await response.json();

          if (typeof data.detail === 'string') message = data.detail;

        } catch (error) {
          // ответ не в формате JSON: остаётся сообщение по умолчанию
        }

        throw new Error(message);

      } catch (error) {

        showToast(error.message || 'Не удалось проверить документ. Повторите попытку.');

        if (analyzeBtn) {

          analyzeBtn.disabled = false;
          analyzeBtn.textContent = 'Проверить документ';

        }

      }

    });

  }


  // =========================================================
  // СИНХРОНИЗАЦИЯ БАЗЫ
  // =========================================================

  const syncBtn = document.getElementById('syncBtn');


  if (syncBtn) {

    syncBtn.addEventListener('click', async () => {

      syncBtn.disabled = true;
      syncBtn.textContent = 'Синхронизация…';


      try {

        const response = await fetch('/api/sync', {
          method: 'POST'
        });


        const data = await response.json();


        if (!response.ok || !data.ok) {

          throw new Error(
            data.error || 'Ошибка синхронизации'
          );

        }


        showToast(
          `База обновлена. Получено РПД: ${data.saved}.`
        );


        window.setTimeout(() => {

          window.location.reload();

        }, 1000);


      } catch (error) {

        showToast(
          error.message || 'Ошибка синхронизации'
        );


      } finally {

        syncBtn.disabled = false;
        syncBtn.textContent = 'Синхронизация базы';

      }

    });

  }


  // =========================================================
  // ПЕРЕИНДЕКСАЦИЯ RAG
  //
  // Кнопки в интерфейсе больше нет.
  // Сам API /api/reindex остаётся в проекте.
  // =========================================================

})();