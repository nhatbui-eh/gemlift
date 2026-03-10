require 'rails_helper'

RSpec.describe 'Movies', type: :request do
  let(:valid_attributes) do
    {
      title: 'The Matrix',
      rating: 'R',
      description: 'A sci-fi classic about simulated reality.',
      release_date: Date.new(1999, 3, 31)
    }
  end

  let(:movie) { create(:movie) }

  describe 'GET /movies' do
    it 'returns a successful response' do
      get movies_path
      expect(response).to have_http_status(:success)
    end

    it 'renders the index template' do
      get movies_path
      expect(response.body).to include('Movies')
    end
  end

  describe 'GET /movies/:id' do
    it 'returns a successful response' do
      get movie_path(movie)
      expect(response).to have_http_status(:success)
    end
  end

  describe 'GET /movies/new' do
    it 'returns a successful response' do
      get new_movie_path
      expect(response).to have_http_status(:success)
    end
  end

  describe 'GET /movies/:id/edit' do
    it 'returns a successful response' do
      get edit_movie_path(movie)
      expect(response).to have_http_status(:success)
    end
  end

  describe 'POST /movies' do
    context 'with valid attributes' do
      it 'creates a new Movie' do
        expect {
          post movies_path, params: { movie: valid_attributes }
        }.to change(Movie, :count).by(1)
      end

      it 'redirects to the created movie' do
        post movies_path, params: { movie: valid_attributes }
        expect(response).to redirect_to(movie_path(Movie.last))
      end
    end

    context 'with invalid attributes' do
      it 'does not create a movie with no title' do
        expect {
          post movies_path, params: { movie: valid_attributes.merge(title: '') }
        }.not_to change(Movie, :count)
      end
    end
  end

  describe 'PATCH /movies/:id' do
    context 'with valid attributes' do
      it 'updates the movie' do
        patch movie_path(movie), params: { movie: { title: 'The Matrix Reloaded' } }
        expect(movie.reload.title).to eq('The Matrix Reloaded')
      end

      it 'redirects to the movie' do
        patch movie_path(movie), params: { movie: { title: 'Updated Title' } }
        expect(response).to redirect_to(movie_path(movie))
      end
    end
  end

  describe 'DELETE /movies/:id' do
    it 'destroys the movie' do
      movie_to_delete = movie
      expect {
        delete movie_path(movie_to_delete)
      }.to change(Movie, :count).by(-1)
    end

    it 'redirects to the movies list' do
      delete movie_path(movie)
      expect(response).to redirect_to(movies_path)
    end
  end
end
